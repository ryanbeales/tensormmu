"""TensorMMU OpenAI & Anthropic Compatible HTTP/SSE Server (`Qwen3-Next` & `Gemma 4`).

Features:
  - OpenAI Endpoints:
      * `GET  /v1/models` (`/models`)
      * `POST /v1/chat/completions` (`/chat/completions`) — JSON + SSE, native `tools` / `tool_choice`,
        `max_tokens=32768` agent default + `thinking_token_budget=6144` (`doug.sh` tuning)
      * `POST /v1/completions` (`/completions`) — JSON + SSE
  - Anthropic Endpoints (for Claude Code, Anthropic SDK, Oh My Pi, etc.):
      * `POST /v1/messages` (`/messages`) — JSON + SSE (`message_start`, `thinking_delta`, `text_delta`,
        `tool_use` / `input_json_delta`, `message_delta`, `message_stop`)
      * `POST /v1/messages/count_tokens` (`/messages/count_tokens`)
  - Kubernetes & Container Probes + Async Download/Compile Readiness Gating:
      * `GET  /livez` & `GET /healthz` — `200 OK` liveness probe
      * `GET  /readyz` — `200 OK` when model is loaded, `503 Service Unavailable` while downloading/compiling/loading
      * Message endpoints return `503` (`Retry-After: 10`) until ready
  - Hardware Safety & Telemetry:
      * `GET  /health`, `GET /v1/tmmu/status` (`/v1/nvm/status`)
      * `POST /v1/tmmu/config` (`/v1/nvm/config`)
      * `GET  /` (Interactive Playground) & `GET /about` (Architecture Explanation Site)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import gc
import heapq
import json
import os
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from aiohttp import web

from decompiler.nvm_serializer import load_nvm_cartridge
from runtime.cuda_graph_decode import (
    dequantize_kv_int4_wht_cuda,
    get_kv_cache_dtype,
    write_kv_pair_int4_wht_cuda,
)
from runtime.dflash2_drafter import (
    DFlash2DraftModule,
    contract_target_layer_hidden,
    resolve_default_dflash_repo,
)
from runtime.grammar_bitmask import (
    JsonGrammarTracker,
    sample_single_token_with_bitmask,
    verify_stochastic_speculative_step,
)
from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS
from runtime.moe_expert_tlb import SparseMoETLBExperts, auto_configure_moe_l2_zero_copy
from runtime.moe_lookahead_router import LookaheadRouterBank
from runtime.native_mtp import NativeMTPModule
from runtime.qwen3_next_kernels import (
    get_gdn_in_proj_dtype,
    hot_quantize_model_gdn_in_proj,
)
from runtime.lossless_bf16_kernels import (
    compress_model_bf16_linears,
    get_lossless_bf16_mode,
)
from runtime.speculative_vm import (
    EagleLiteDraftHead,
    PromptLookupDrafter,
    SpeculativeDecodeStats,
    SpeculativeVMGenerator,
    _LMHeadInputCaptureHook,
    resolve_eos_token_ids,
)
from runtime.vision_sidecar import (
    MultimodalPrefillBundle,
    VisionSidecar,
    extract_multimodal_messages,
    messages_have_images,
)
from tensormmu.hardware_safety import FitAssessment, assess_cartridge_fit
from tensormmu.tool_parser import (
    ParsedToolCall,
    Qwen4NativeChatFormatter,
    ToolAwareStreamFilter,
    anthropic_messages_to_openai,
    extract_allowed_tool_names,
    inject_post_tools_format_guard,
    normalize_chat_messages_with_tools,
    normalize_openai_tools,
    parse_tool_calls_from_output,
)

# Per `doug.sh/posts/tuning-a-local-coding-agent-oh-my-pi/`:
# 8,192 truncates file writes mid-tool-call once thinking uses ~6,000 tokens.
# Defaulting `max_tokens` to 32,768 (backed by growable static KV buffers) + bounding thinking
# to `6,144` tokens prevents mid-file truncation without wasting upfront VRAM.
DEFAULT_AGENT_MAX_TOKENS = int(os.environ.get("TMMU_DEFAULT_MAX_TOKENS", "32768"))
DEFAULT_THINKING_BUDGET = int(os.environ.get("TMMU_THINKING_BUDGET", "6144"))

_EFFORT_TO_BUDGET = {
    "minimal": 1024,
    "low": 2048,
    "medium": 6144,
    "high": 12288,
    "xhigh": 20480,
}

from runtime.multi_agent_batcher import (
    BatchGenTicket,
    MultiAgentBatchScheduler,
)
from runtime.radix_prefix_cache import (
    RadixPrefixCache,
    RadixPrefixMatch,
    _QuantizedINT4WHTKVTensor,
    _QuantizedKVTensor,
    clone_cache_tree_to_device as _clone_cache_tree_to_device,
    compute_radix_prefill_checkpoints,
    dequantize_kv_to_device as _dequantize_kv_to_device,
    estimate_cache_tree_bytes as _estimate_cache_tree_bytes,
    quantize_kv_to_device as _quantize_kv_to_device,
)

_PREFIX_CACHE_MIN_TOKENS = max(32, int(os.environ.get("TMMU_RADIX_MIN_TOKENS", "128").strip() or "128"))
_PREFIX_CACHE_MAX_ENTRIES = 48
_PREFIX_CACHE_MAX_CPU_BYTES = max(
    256 * (1024 ** 2),
    int(os.environ.get("TMMU_PREFIX_CACHE_RAM_MB", "3072").strip() or "3072") * (1024 ** 2),
)


class _DFlashTargetTapHooks:
    """Captures and contracts DFlash2 `target_layer_ids` outputs during chunked prefill or eager fallback."""

    def __init__(self, model: torch.nn.Module, drafter: DFlash2DraftModule) -> None:
        from decompiler.hooks import resolve_decoder_layers

        dec_layers = resolve_decoder_layers(model)
        text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.hc_count = int(getattr(text_cfg, "hc_count", 1) or 1)
        self.hidden_size = int(text_cfg.hidden_size)
        self.hc_tap_mode = drafter.hc_tap_mode
        self.enabled: bool = False
        self.rel_start: int = 0
        self.num_slots = len(drafter.target_layer_ids)
        self._slots: List[Optional[torch.Tensor]] = [None] * self.num_slots
        self._handles: List[Any] = []

        base_m = getattr(model, "model", model)
        lm_inner = getattr(base_m, "language_model", base_m)
        final_mixer = getattr(lm_inner, "hyper_connection_mixer", None)

        for slot_i, lid in enumerate(drafter.target_layer_ids):
            next_hc = None
            hook_target = dec_layers[lid]
            if self.hc_count > 1 and self.hc_tap_mode == "post_next_hc_mix":
                if lid + 1 < len(dec_layers):
                    next_lyr = dec_layers[lid + 1]
                    next_hc = getattr(next_lyr, "attn_hyper_connection", None)
                    if next_hc is not None and getattr(next_lyr, "ple", None) is None:
                        hook_target = next_hc
                        next_hc = None
                elif final_mixer is not None:
                    hook_target = final_mixer

            def _make_hook(s_idx: int, nhc: Any):
                def _fn(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self.enabled:
                        return
                    h_raw = out[0] if isinstance(out, tuple) else out
                    if not isinstance(h_raw, torch.Tensor):
                        return
                    h_sub = h_raw[:, self.rel_start :, :] if self.rel_start > 0 else h_raw
                    if int(h_sub.shape[1]) <= 0:
                        self._slots[s_idx] = None
                        return
                    self._slots[s_idx] = contract_target_layer_hidden(
                        h_sub.detach(),
                        hc_count=self.hc_count,
                        target_hidden_size=self.hidden_size,
                        hc_tap_mode=self.hc_tap_mode,
                        next_hc_module=nhc,
                    )

                return _fn

            self._handles.append(hook_target.register_forward_hook(_make_hook(slot_i, next_hc)))

    def arm(self, rel_start: int = 0) -> None:
        self.enabled = True
        self.rel_start = max(0, int(rel_start))
        for i in range(self.num_slots):
            self._slots[i] = None

    def disarm(self) -> None:
        self.enabled = False
        self.rel_start = 0
        for i in range(self.num_slots):
            self._slots[i] = None

    def pop_concat(self) -> Optional[torch.Tensor]:
        if any(s is None for s in self._slots):
            self.disarm()
            return None
        cat = torch.cat([s for s in self._slots if s is not None], dim=-1)
        for i in range(self.num_slots):
            self._slots[i] = None
        return cat

    def close(self) -> None:
        self.disarm()
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _has_eagle_draft_head(nvm_dir: str) -> bool:
    return os.path.isfile(os.path.join(nvm_dir, "eagle_draft_head.safetensors")) and os.path.isfile(
        os.path.join(nvm_dir, "eagle_draft_meta.json")
    )


def _strip_cart_suffix(name: str) -> str:
    for suf in (".tmmu", ".nvm"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _discover_nvm_cartridges(checkpoints_dir: str, active_nvm_dir: str) -> Dict[str, str]:
    """Maps model IDs (with and without `.nvm`/`.tmmu`) to absolute cartridge paths."""
    mapping: Dict[str, str] = {}
    if active_nvm_dir:
        abs_active = os.path.abspath(active_nvm_dir)
        if os.path.isdir(abs_active) and os.path.isfile(os.path.join(abs_active, "manifest.json")):
            base = os.path.basename(abs_active)
            mapping[base] = abs_active
            mapping[_strip_cart_suffix(base)] = abs_active

    if checkpoints_dir:
        abs_ckpt = os.path.abspath(checkpoints_dir)
        if os.path.isdir(abs_ckpt):
            for entry in sorted(os.listdir(abs_ckpt)):
                cand = os.path.join(abs_ckpt, entry)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "manifest.json")):
                    mapping[entry] = cand
                    mapping[_strip_cart_suffix(entry)] = cand
    return mapping


def resolve_sampling_params(body: Dict[str, Any]) -> Tuple[float, float, int, float, float, float]:
    """Resolves `(temperature, top_p, top_k, repetition_penalty, presence_penalty, frequency_penalty)`.

    When a client omits sampling parameters (or passes `None`), falls back to optional server env defaults
    (`TMMU_DEFAULT_TEMPERATURE`, `TMMU_DEFAULT_TOP_P`, `TMMU_DEFAULT_TOP_K`, `TMMU_DEFAULT_REPETITION_PENALTY`,
    `TMMU_DEFAULT_PRESENCE_PENALTY`, `TMMU_DEFAULT_FREQUENCY_PENALTY`). Explicit `temperature=0.0` stays pure
    greedy (default penalties are not forced unless explicitly passed by the client).
    """
    def _env_f(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def _env_i(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    explicit_temp = body.get("temperature") is not None
    temperature = float(body["temperature"]) if explicit_temp else _env_f("TMMU_DEFAULT_TEMPERATURE", 0.0)
    explicit_greedy = explicit_temp and temperature <= 1e-5

    top_p = (
        float(body["top_p"])
        if body.get("top_p") is not None
        else (1.0 if explicit_greedy else _env_f("TMMU_DEFAULT_TOP_P", 1.0))
    )
    top_k = (
        int(body["top_k"])
        if body.get("top_k") is not None
        else (0 if explicit_greedy else _env_i("TMMU_DEFAULT_TOP_K", 0))
    )
    repetition_penalty = (
        float(body["repetition_penalty"])
        if body.get("repetition_penalty") is not None
        else (1.0 if explicit_greedy else _env_f("TMMU_DEFAULT_REPETITION_PENALTY", 1.0))
    )
    presence_penalty = (
        float(body["presence_penalty"])
        if body.get("presence_penalty") is not None
        else (0.0 if explicit_greedy else _env_f("TMMU_DEFAULT_PRESENCE_PENALTY", 0.0))
    )
    frequency_penalty = (
        float(body["frequency_penalty"])
        if body.get("frequency_penalty") is not None
        else (0.0 if explicit_greedy else _env_f("TMMU_DEFAULT_FREQUENCY_PENALTY", 0.0))
    )
    return temperature, top_p, top_k, repetition_penalty, presence_penalty, frequency_penalty


def detect_repetition_loop(
    gen_ids: Sequence[int],
    min_period: int = 1,
    max_period: int = 64,
) -> Optional[int]:
    """Detects an exact runaway periodic repetition loop at the tail of `gen_ids`.

    Returns the detected loop period `p` if the tail repeats identically for at least
    `max(48, p * min_reps)` tokens (`min_reps = 16` for `p <= 3`, `8` for `p <= 8`, `6` for `p > 8`),
    else `None`. Runs in microseconds via C-level list slice equality.
    """
    n = len(gen_ids)
    if n < 48:
        return None
    for p in range(max(1, int(min_period)), int(max_period) + 1):
        min_reps = 16 if p <= 3 else (8 if p <= 8 else 6)
        span = max(48, p * min_reps)
        if n < span:
            continue
        if gen_ids[-span : -p] == gen_ids[-span + p :]:
            return p
    return None


def _sample_next_token(
    logits_1d: torch.Tensor,
    seen_ids: Sequence[int],
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    generated_ids: Optional[Sequence[int]] = None,
    gen_rng: Optional[torch.Generator] = None,
) -> int:
    """Samples a single token from `logits_1d` (`[V]`) on GPU."""
    scores = logits_1d.float().clone()
    V = int(scores.shape[-1])
    if repetition_penalty != 1.0 and repetition_penalty > 0.0 and seen_ids:
        uniq_ids = torch.tensor([int(u) for u in set(seen_ids[-512:]) if 0 <= int(u) < V], dtype=torch.long, device=scores.device)
        if uniq_ids.numel() > 0:
            vals = scores.index_select(0, uniq_ids)
            vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            scores.index_copy_(0, uniq_ids, vals)

    pres_p = float(presence_penalty or 0.0)
    freq_p = float(frequency_penalty or 0.0)
    if pres_p != 0.0 or freq_p != 0.0:
        gen_src = seen_ids if generated_ids is None else generated_ids
        g_tail = list(gen_src[-1024:])
        if g_tail:
            counts: Dict[int, int] = {}
            for tok in g_tail:
                ti = int(tok)
                if 0 <= ti < V:
                    counts[ti] = counts.get(ti, 0) + 1
            if counts:
                c_idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=scores.device)
                c_pen = torch.tensor(
                    [pres_p + freq_p * float(cnt) for cnt in counts.values()],
                    dtype=torch.float32,
                    device=scores.device,
                )
                scores.index_add_(0, c_idx, -c_pen)

    if temperature <= 1e-5:
        return int(scores.argmax(dim=-1).item())

    scores.div_(max(1e-5, float(temperature)))

    if top_k is not None and int(top_k) > 0:
        k_val = min(int(top_k), int(scores.shape[-1]))
        kth = torch.topk(scores, k_val, dim=-1).values[..., -1]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs - sorted_probs > float(top_p)
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs.div_(sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12))
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=gen_rng)
        return int(sorted_idx.gather(-1, sampled_pos).item())

    sampled = torch.multinomial(probs, num_samples=1, generator=gen_rng)
    return int(sampled.item())


class _IncrementalTokenTextDecoder:
    """Decodes streamed token IDs into valid UTF-8 deltas without emitting broken multi-byte `\\ufffd` chars."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.all_ids: List[int] = []
        self.emitted_text_len: int = 0

    def push(self, new_ids: Sequence[int], final: bool = False) -> str:
        if new_ids:
            self.all_ids.extend(int(t) for t in new_ids)
        full_text = self.tokenizer.decode(self.all_ids, skip_special_tokens=True)
        if not final and full_text.endswith("\ufffd"):
            safe_len = len(full_text.rstrip("\ufffd"))
            if safe_len <= self.emitted_text_len:
                return ""
            delta = full_text[self.emitted_text_len : safe_len]
            self.emitted_text_len = safe_len
            return delta
        if len(full_text) <= self.emitted_text_len:
            return ""
        delta = full_text[self.emitted_text_len :]
        self.emitted_text_len = len(full_text)
        return delta

    @property
    def full_text(self) -> str:
        return self.tokenizer.decode(self.all_ids, skip_special_tokens=True)


def _strip_known_special(text: str) -> str:
    for sp in ("<bos>", "<eos>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<pad>"):
        text = text.replace(sp, "")
    return text


def _tok_id_or_none(tokenizer: Any, tok_str: str) -> Optional[int]:
    if tokenizer is None or not hasattr(tokenizer, "convert_tokens_to_ids"):
        return None
    unk = getattr(tokenizer, "unk_token_id", -1)
    tid = tokenizer.convert_tokens_to_ids(tok_str)
    if isinstance(tid, int) and tid >= 0 and tid != unk:
        return int(tid)
    return None


def _split_thinking_and_answer(
    raw_ids: Sequence[int],
    tokenizer: Any,
    prompt_opened_thought: bool = False,
) -> Tuple[Optional[str], str, str]:
    """Extracts `(reasoning_or_None, answer_clean, raw_answer_with_special)` for Qwen4, Qwen3-Next, and Gemma 4."""
    id_list = list(raw_ids)
    if not id_list:
        return None, "", ""

    gemma_channel_open_id = _tok_id_or_none(tokenizer, "<|channel>")
    gemma_open_id = _tok_id_or_none(tokenizer, "<|channel>thought")
    gemma_close_id = _tok_id_or_none(tokenizer, "<channel|>")
    think_open_id = _tok_id_or_none(tokenizer, "<think>")
    think_close_id = _tok_id_or_none(tokenizer, "</think>")
    mistral_open_id = _tok_id_or_none(tokenizer, "[THINK]")
    mistral_close_id = _tok_id_or_none(tokenizer, "[/THINK]")
    tool_open_ids = {
        tid
        for tid in (
            _tok_id_or_none(tokenizer, "<tool_call>"),
            _tok_id_or_none(tokenizer, "<|tool_call>"),
            _tok_id_or_none(tokenizer, "[TOOL_CALLS]"),
        )
        if tid is not None
    }

    # 1. Exact special-token ID split for Gemma 4 (`<channel|>`)
    if gemma_close_id is not None and gemma_close_id in id_list:
        pos = id_list.index(gemma_close_id)
        t_ids = id_list[:pos]
        if t_ids and gemma_open_id is not None and t_ids[0] == gemma_open_id:
            t_ids = t_ids[1:]
        ans_ids = id_list[pos + 1 :]
        t_raw = tokenizer.decode(t_ids, skip_special_tokens=False)
        if "<|channel>thought" in t_raw:
            t_raw = t_raw.split("<|channel>thought", 1)[1]
        elif "<|channel>" in t_raw:
            t_raw = t_raw.split("<|channel>", 1)[1]
            if t_raw.startswith("thought"):
                t_raw = t_raw[len("thought") :]
        thought_clean = _strip_known_special(t_raw).strip()
        rest_clean = tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
        rest_raw = tokenizer.decode(ans_ids, skip_special_tokens=False)
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    # 2. Exact special-token ID split for Qwen4 / Qwen3 (`</think>`, e.g. special token 248069)
    if think_close_id is not None and think_close_id in id_list:
        pos = id_list.index(think_close_id)
        t_ids = id_list[:pos]
        if t_ids and think_open_id is not None and t_ids[0] == think_open_id:
            t_ids = t_ids[1:]
        ans_ids = id_list[pos + 1 :]
        thought_clean = _strip_known_special(tokenizer.decode(t_ids, skip_special_tokens=True)).replace(
            "<think>", ""
        ).strip()
        rest_clean = tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
        rest_raw = tokenizer.decode(ans_ids, skip_special_tokens=False)
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    # 2b. Exact special-token ID split for Mistral 5 / NemoChonk (`[THINK]` ... `[/THINK]`)
    if mistral_close_id is not None and mistral_close_id in id_list:
        pos = id_list.index(mistral_close_id)
        t_ids = id_list[:pos]
        if t_ids and mistral_open_id is not None and t_ids[0] == mistral_open_id:
            t_ids = t_ids[1:]
        ans_ids = id_list[pos + 1 :]
        thought_clean = _strip_known_special(tokenizer.decode(t_ids, skip_special_tokens=True)).replace(
            "[THINK]", ""
        ).strip()
        rest_clean = tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
        rest_raw = tokenizer.decode(ans_ids, skip_special_tokens=False)
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    raw_with_spec = tokenizer.decode(id_list, skip_special_tokens=False)
    clean_full = tokenizer.decode(id_list, skip_special_tokens=True)

    # 3. Text fallback when `<channel|>` or `</think>` is multi-token BPE text rather than a single special ID
    if "<channel|>" in raw_with_spec:
        after_open = (
            raw_with_spec.split("<|channel>thought", 1)[1]
            if "<|channel>thought" in raw_with_spec
            else raw_with_spec
        )
        thought_part, rest_raw = after_open.split("<channel|>", 1)
        thought_clean = _strip_known_special(thought_part).lstrip("\n").strip()
        rest_clean = _strip_known_special(rest_raw).lstrip("\n")
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    if "</think>" in raw_with_spec:
        after_open_raw = raw_with_spec.split("<think>", 1)[1] if "<think>" in raw_with_spec else raw_with_spec
        thought_raw, rest_raw = after_open_raw.split("</think>", 1)
        if "</think>" in clean_full:
            after_open_clean = clean_full.split("<think>", 1)[1] if "<think>" in clean_full else clean_full
            thought_part, rest_part = after_open_clean.split("</think>", 1)
            thought_clean = thought_part.strip()
            rest_clean = rest_part.lstrip("\n")
        else:
            thought_clean = _strip_known_special(thought_raw).strip()
            rest_clean = _strip_known_special(rest_raw).lstrip("\n")
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    if "[/THINK]" in raw_with_spec:
        after_open_raw = raw_with_spec.split("[THINK]", 1)[1] if "[THINK]" in raw_with_spec else raw_with_spec
        thought_raw, rest_raw = after_open_raw.split("[/THINK]", 1)
        if "[/THINK]" in clean_full:
            after_open_clean = clean_full.split("[THINK]", 1)[1] if "[THINK]" in clean_full else clean_full
            thought_part, rest_part = after_open_clean.split("[/THINK]", 1)
            thought_clean = thought_part.strip()
            rest_clean = rest_part.lstrip("\n")
        else:
            thought_clean = _strip_known_special(thought_raw).strip()
            rest_clean = _strip_known_special(rest_raw).lstrip("\n")
        return (thought_clean if thought_clean else None), rest_clean, rest_raw

    # 4. Unclosed thinking block (`</think>` / `[/THINK]` omitted before tool call or truncated at `max_tokens`)
    opened_thought = bool(
        prompt_opened_thought
        or (think_open_id is not None and id_list[0] == think_open_id)
        or (mistral_open_id is not None and id_list[0] == mistral_open_id)
        or (gemma_open_id is not None and id_list[0] == gemma_open_id)
        or (gemma_channel_open_id is not None and id_list[0] == gemma_channel_open_id)
        or raw_with_spec.lstrip().startswith(("<think>", "[THINK]", "<|channel>thought"))
    )
    if opened_thought:
        tc_pos = next((i for i, t in enumerate(id_list) if t in tool_open_ids), None)
        if tc_pos is not None:
            t_ids = id_list[:tc_pos]
            if t_ids and t_ids[0] in (think_open_id, mistral_open_id, gemma_open_id):
                t_ids = t_ids[1:]
            ans_ids = id_list[tc_pos:]
            thought_clean = (
                _strip_known_special(tokenizer.decode(t_ids, skip_special_tokens=True))
                .replace("<think>", "")
                .replace("[THINK]", "")
                .replace("<|channel>thought", "")
                .strip()
            )
            rest_clean = tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
            rest_raw = tokenizer.decode(ans_ids, skip_special_tokens=False)
            return (thought_clean if thought_clean else None), rest_clean, rest_raw

        for mk in ("<tool_call>", "<|tool_call>", "[TOOL_CALLS]"):
            mk_pos = raw_with_spec.find(mk)
            if mk_pos != -1:
                thought_raw = raw_with_spec[:mk_pos]
                rest_raw = raw_with_spec[mk_pos:]
                thought_clean = (
                    _strip_known_special(thought_raw)
                    .replace("<think>", "")
                    .replace("[THINK]", "")
                    .replace("<|channel>thought", "")
                    .strip()
                )
                return (thought_clean if thought_clean else None), _strip_known_special(rest_raw).lstrip("\n"), rest_raw

        thought_clean = (
            _strip_known_special(clean_full)
            .replace("<think>", "")
            .replace("[THINK]", "")
            .replace("<|channel>thought", "")
            .strip()
        )
        return (thought_clean if thought_clean else None), "", ""

    return None, clean_full, raw_with_spec


def _env_dflash_adaptive_default() -> bool:
    raw = os.environ.get("TMMU_DFLASH_ADAPTIVE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return not bool(os.environ.get("TMMU_DFLASH_BLOCK_SIZE", "").strip())


class _AdaptiveDFlashController:
    """Asymmetric saturation-EMA controller selecting DFlash2 verify block width `B in {6, 8, 10, 12}`.

    Exploits causal DFlash2 prefix-invariance: a single `B = 12` (`K = 11`) drafter CUDA Graph (`~0.62 ms`)
    produces 11 draft tokens, and the controller slices `draft_toks[:k_verify]` (`k_verify in {5, 7, 9, 11}`)
    so the 40-layer Sparse-MoE target verifier avoids wasted unique-expert fan-out during low-acceptance
    `<think>` / stochastic phases (`B = 6..8`) while surging to `B = 10..12` (`240-250+ tok/s`) whenever
    recent steps saturate the current draft window.
    """

    def __init__(self, max_block_size: int = 12) -> None:
        self.max_b = max(6, min(MAX_FUSED_DECODE_TOKENS, int(max_block_size)))
        base_ladder = [b for b in (6, 8, 10, 12, 14, 16) if b <= self.max_b]
        if self.max_b not in base_ladder:
            base_ladder.append(self.max_b)
            base_ladder.sort()
        self.ladder: Tuple[int, ...] = tuple(base_ladder)
        self.b_cur: int = 8 if 8 in self.ladder else self.ladder[-1]
        self.sat_ema: float = 0.30
        self.emit_ema: float = 4.50
        self.consec_full: int = 0
        self.consec_low: int = 0
        self.step_hist: Dict[int, int] = {}

    @property
    def current_k(self) -> int:
        return self.b_cur - 1

    def on_exit_thinking(self) -> None:
        """Immediately restores `B = 8` when transitioning from `<think>` reasoning into structured answer/code."""
        if self.b_cur < 8 and 8 in self.ladder:
            self.b_cur = 8
            self.emit_ema = max(self.emit_ema, 4.20)
            self.consec_low = 0

    def record_step(
        self,
        k_requested: int,
        k_verified: int,
        n_accepted: int,
        rem_clipped: bool = False,
        allow_b6: bool = True,
    ) -> None:
        if k_requested <= 0:
            return
        b_used = k_verified + 1
        self.step_hist[b_used] = self.step_hist.get(b_used, 0) + 1
        if rem_clipped and n_accepted >= k_requested:
            return

        is_full = n_accepted >= k_requested
        is_near_full = n_accepted >= max(1, k_requested - 1)
        self.sat_ema = 0.70 * self.sat_ema + (0.30 if is_full else 0.0)
        self.emit_ema = 0.70 * self.emit_ema + 0.30 * float(n_accepted + 1)
        self.consec_full = (self.consec_full + 1) if is_full else 0
        self.consec_low = (self.consec_low + 1) if (n_accepted <= 1) else 0

        idx = self.ladder.index(self.b_cur) if self.b_cur in self.ladder else 0
        b = self.b_cur

        if b <= 6:
            if idx + 1 < len(self.ladder) and (
                not allow_b6 or self.consec_full >= 1 or (self.sat_ema >= 0.24 and self.emit_ema >= 3.35)
            ):
                self.b_cur = self.ladder[idx + 1]
                self.consec_full = 0
                self.consec_low = 0
        elif b == 8:
            if idx + 1 < len(self.ladder) and (
                self.consec_full >= 2
                or (self.sat_ema >= 0.42 and is_near_full)
                or (self.emit_ema >= 6.10 and is_near_full)
            ):
                self.b_cur = self.ladder[idx + 1]
                self.consec_full = 0
                self.sat_ema = 0.35
            elif (
                allow_b6
                and idx > 0
                and (
                    (self.consec_low >= 2 and self.emit_ema < 3.15)
                    or (self.emit_ema < 2.85 and self.sat_ema < 0.12)
                )
            ):
                self.b_cur = self.ladder[idx - 1]
                self.consec_low = 0
        elif b == 10:
            if idx + 1 < len(self.ladder) and (
                self.consec_full >= 2
                or (self.sat_ema >= 0.48 and is_near_full)
                or (self.emit_ema >= 7.20 and is_near_full)
            ):
                self.b_cur = self.ladder[idx + 1]
                self.consec_full = 0
                self.sat_ema = 0.40
            elif idx > 0 and (n_accepted <= 4 or self.emit_ema < 5.40):
                self.b_cur = self.ladder[idx - 1]
                self.consec_full = 0
        else:
            if n_accepted <= 3 and 8 in self.ladder:
                self.b_cur = 8
                self.consec_full = 0
            elif idx > 0 and (n_accepted <= (b - 7) or self.emit_ema < float(b) - 5.50):
                self.b_cur = self.ladder[idx - 1]
                self.consec_full = 0
            elif idx + 1 < len(self.ladder) and (
                self.consec_full >= 3 or (self.sat_ema >= 0.58 and is_near_full)
            ):
                self.b_cur = self.ladder[idx + 1]
                self.consec_full = 0
                self.sat_ema = 0.45


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Returns True for PyTorch `torch.OutOfMemoryError` or CUDA out-of-memory `RuntimeError`."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return ("out of memory" in msg) or ("cuda error: out of memory" in msg)
    return False


class TensorMMUEngine:
    """Thread-safe GPU Virtual Memory engine exposing `.tmmu`/`.nvm` cartridges to OpenAI & Anthropic agents."""

    def __init__(
        self,
        nvm_dir: Optional[str] = None,
        checkpoints_dir: str = "checkpoints",
        device: str = "cuda:0",
        vm_mode: str = "vm_paged",
        tlb_slots: Optional[int] = None,
        tlb_strategy: Optional[str] = None,
        page_storage: Optional[str] = None,
        draft_mode: str = "two_tier",
        dflash_model: Optional[str] = None,
        confidence_gated_moe: bool = True,
        auto_swap_model: bool = False,
        default_max_tokens: int = DEFAULT_AGENT_MAX_TOKENS,
        default_thinking_budget: int = DEFAULT_THINKING_BUDGET,
        force_unsafe_load: bool = False,
        defer_load: bool = False,
        target_model_hint: str = "",
    ) -> None:
        self.checkpoints_dir = os.path.abspath(checkpoints_dir)
        self.device = device
        self.auto_swap_model = bool(auto_swap_model)
        self.confidence_gated_moe = bool(confidence_gated_moe)
        self.default_max_tokens = max(64, int(default_max_tokens))
        self.default_thinking_budget = max(0, int(default_thinking_budget))
        self.force_unsafe_load = bool(force_unsafe_load)

        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Any = None
        self.qwen4_formatter: Optional[Qwen4NativeChatFormatter] = None
        self.paged_layers: Dict[int, Any] = {}
        self.lut_pool: Any = None
        self.ple_offloader: Any = None
        self.manifest: Dict[str, Any] = {}
        self.draft_head: Optional[EagleLiteDraftHead] = None
        self.native_mtp: Optional[NativeMTPModule] = None
        self.dflash_drafter: Optional[DFlash2DraftModule] = None
        self.vision_sidecar: Optional[VisionSidecar] = None
        self.dflash_model_spec: Optional[str] = dflash_model or (os.environ.get("TMMU_DFLASH_MODEL", "").strip() or None)
        self.dflash_adaptive: bool = _env_dflash_adaptive_default()
        self.lookahead_bank: Optional[LookaheadRouterBank] = None
        self.pld_drafter = PromptLookupDrafter()
        self.fit_assessment: Optional[FitAssessment] = None

        self.active_nvm_dir: str = ""
        self.active_model_id: str = target_model_hint or (_strip_cart_suffix(os.path.basename(nvm_dir)) if nvm_dir else "")
        self.vm_mode: str = vm_mode
        self.tlb_slots: Optional[int] = tlb_slots
        self.tlb_strategy: str = tlb_strategy or ""
        self.page_storage: str = page_storage or ""
        self.draft_mode: str = draft_mode
        self.requests_served: int = 0
        self.total_emitted_tokens: int = 0
        self.last_request_telemetry: Optional[Dict[str, Any]] = None
        self.vram_pressure_reclaims: int = 0
        self.last_vram_reclaim: Optional[Dict[str, Any]] = None
        self.initial_tlb_slots: Optional[int] = tlb_slots
        self.batch_scheduler: Optional[MultiAgentBatchScheduler] = None
        self.radix_cache = RadixPrefixCache(
            min_tokens=_PREFIX_CACHE_MIN_TOKENS,
            max_cpu_bytes=_PREFIX_CACHE_MAX_CPU_BYTES,
            max_checkpoints=_PREFIX_CACHE_MAX_ENTRIES,
        )
        self._last_shared_prefix_len: int = 0

        # Async lifecycle state for Docker / Kubernetes startup (`initializing` -> `downloading` -> `compiling` -> `loading` -> `ready` | `failed`)
        self._state_lock = threading.Lock()
        self.lifecycle_state: str = "initializing"
        self.lifecycle_detail: str = "Starting TensorMMU server..."
        self.lifecycle_progress_pct: Optional[float] = None
        self.lifecycle_error: Optional[str] = None
        self.started_at_ts: float = time.time()

        if nvm_dir and not defer_load:
            self.load_cartridge(
                nvm_dir=nvm_dir,
                vm_mode=vm_mode,
                tlb_slots=tlb_slots,
                tlb_strategy=tlb_strategy,
                page_storage=page_storage,
                draft_mode=draft_mode,
                dflash_model=self.dflash_model_spec,
            )

    @property
    def is_ready(self) -> bool:
        return self.lifecycle_state == "ready" and self.model is not None and self.tokenizer is not None

    def set_bootstrap_state(
        self,
        state: str,
        detail: str = "",
        progress_pct: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._state_lock:
            self.lifecycle_state = state
            if detail:
                self.lifecycle_detail = detail
            self.lifecycle_progress_pct = progress_pct
            self.lifecycle_error = error

    def save_warm_tlb_profile(self) -> bool:
        """Persists each MoE layer's warmed L1+L2 expert rank order into `<cart_dir>/warm_tlb_profile.json`."""
        if not self.active_nvm_dir or not self.paged_layers:
            return False
        if os.environ.get("TMMU_DISABLE_WARM_PROFILE", "").strip() == "1":
            return False
        moe_layers = {k: v for k, v in self.paged_layers.items() if isinstance(v, SparseMoETLBExperts)}
        if not moe_layers:
            return False
        total_activity = sum(
            int(m.tlb_cache._page_hits + m.tlb_cache._l2_zero_copy_hits) for m in moe_layers.values()
        )
        if total_activity < 500:
            return False
        profile: Dict[str, List[int]] = {}
        for l_idx, m in moe_layers.items():
            tlb = m.tlb_cache
            # Order currently hot L1 experts by recency (`_slot_last_used`), then warm L2 experts, then remaining ranks
            l1_pairs = [
                (int(tlb._slot_last_used[s]), int(e))
                for s, e in enumerate(tlb._slot_to_expert)
                if 0 <= int(e) < tlb.num_experts
            ]
            l1_pairs.sort(key=lambda x: x[0], reverse=True)
            ordered: List[int] = [e for _, e in l1_pairs]
            seen = set(ordered)
            for e in tlb._l2_slot_to_expert:
                ei = int(e)
                if 0 <= ei < tlb.num_experts and ei not in seen:
                    ordered.append(ei)
                    seen.add(ei)
            for e in tlb.freq_rank_list:
                ei = int(e)
                if ei not in seen:
                    ordered.append(ei)
                    seen.add(ei)
            profile[str(l_idx)] = ordered
        out_path = os.path.join(self.active_nvm_dir, "warm_tlb_profile.json")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(profile, f)
            return True
        except Exception:
            return False

    @staticmethod
    def _apply_warm_tlb_profile(cart_dir: str, paged_layers: Dict[int, Any]) -> bool:
        """Restores warmed L1+L2 expert seeding from `<cart_dir>/warm_tlb_profile.json` if present."""
        if os.environ.get("TMMU_DISABLE_WARM_PROFILE", "").strip() == "1":
            return False
        prof_path = os.path.join(cart_dir, "warm_tlb_profile.json")
        if not os.path.isfile(prof_path):
            return False
        try:
            with open(prof_path, "r", encoding="utf-8") as f:
                profile = json.load(f)
            if not isinstance(profile, dict):
                return False
            applied = False
            for l_idx, m in paged_layers.items():
                if not isinstance(m, SparseMoETLBExperts) or m.mode != "vm_paged":
                    continue
                ranks = profile.get(str(l_idx))
                if isinstance(ranks, list) and len(ranks) == m.num_experts:
                    m.tlb_cache.freq_rank_list = [int(x) for x in ranks]
                    m.tlb_cache.clear_cache()
                    m.tlb_cache.seed_default_experts()
                    m.tlb_cache._reseed_l2_disjoint_from_l1()
                    applied = True
            return applied
        except Exception:
            return False

    def clear_prefix_cache(self) -> None:
        self.radix_cache.clear()

    def _find_best_prefix_entry(
        self,
        prompt_list: List[int],
        require_dflash: bool = False,
        require_mtp: bool = False,
    ) -> Optional[RadixPrefixMatch]:
        """Finds the deepest cached prefix `< len(prompt_list)` in the CPU Radix Trie (`0` VRAM)."""
        return self.radix_cache.match_prefix(
            prompt_list,
            require_dflash=require_dflash,
            require_mtp=require_mtp,
        )

    def _store_prefix_entry(
        self,
        token_ids: Sequence[int],
        pkv_cpu: Any,
        h_tail_cpu: torch.Tensor,
        mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]],
        pinned_system: bool = False,
        dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        self.radix_cache.insert(
            token_ids=token_ids,
            pkv_cpu=pkv_cpu,
            h_tail_cpu=h_tail_cpu,
            mtp_kv_cpu=mtp_kv_cpu,
            dflash_kv_cpu=dflash_kv_cpu,
            pinned_system=pinned_system,
        )

    def _unload_current(self) -> None:
        self.clear_prefix_cache()
        if self.model is not None:
            self.save_warm_tlb_profile()
            runner = getattr(self.model, "_nvm_graph_runner", None)
            if runner is not None:
                runner.release()
                self.model._nvm_graph_runner = None
            for m in self.paged_layers.values():
                if hasattr(m, "release_tlb"):
                    m.release_tlb()
            self.paged_layers.clear()
            self.draft_head = None
            if self.native_mtp is not None:
                self.native_mtp.release()
                self.native_mtp = None
            if self.dflash_drafter is not None:
                self.dflash_drafter.release()
                self.dflash_drafter = None
            if self.vision_sidecar is not None:
                self.vision_sidecar.release()
                self.vision_sidecar = None
            self.lookahead_bank = None
            self.ple_offloader = None
            self.lut_pool = None
            self.model = None
            self.tokenizer = None
            self.qwen4_formatter = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if hasattr(torch._C, "_host_emptyCache"):
                torch._C._host_emptyCache()

    def load_cartridge(
        self,
        nvm_dir: str,
        vm_mode: str = "vm_paged",
        tlb_slots: Optional[int] = None,
        tlb_strategy: Optional[str] = None,
        page_storage: Optional[str] = None,
        draft_mode: Optional[str] = None,
        dflash_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        cart_dir = os.path.abspath(nvm_dir)
        if not os.path.isfile(os.path.join(cart_dir, "manifest.json")):
            raise FileNotFoundError(f"No `manifest.json` found in '{cart_dir}'.")

        self.set_bootstrap_state("loading", f"Checking GPU fit and loading cartridge `{os.path.basename(cart_dir)}`...")
        self._unload_current()

        # Pre-flight GPU & RAM safety check + dynamic `tlb_slots` auto-scaling (RTX 30/40/50 -> AWS L40S/A100/H100)
        fit = assess_cartridge_fit(
            cartridge_dir=cart_dir,
            device=self.device,
            requested_vm_mode=vm_mode,
            requested_tlb_slots=tlb_slots,
        )
        self.fit_assessment = fit
        print(fit.format_banner(), flush=True)
        if not fit.ok_to_proceed and not self.force_unsafe_load:
            err_msg = "; ".join(fit.errors) or "Hardware pre-flight check failed."
            self.set_bootstrap_state("failed", detail=err_msg, error=err_msg)
            raise RuntimeError(f"TensorMMU GPU Safety Check blocked unsafe load (pass --force to override): {err_msg}")

        eff_vm_mode = fit.recommended_vm_mode if not self.force_unsafe_load else vm_mode
        eff_tlb_slots = fit.recommended_tlb_slots if (tlb_slots is None or not self.force_unsafe_load) else tlb_slots

        with open(os.path.join(cart_dir, "manifest.json"), "r", encoding="utf-8") as f:
            raw_manifest = json.load(f)

        is_moe = raw_manifest.get("format_version") == "nvm_moe_v1"
        eff_storage = page_storage or ("nvme_mmap" if is_moe else "pinned_ram")
        if tlb_strategy:
            eff_strategy = tlb_strategy
        elif is_moe:
            eff_strategy = "overlap_shared_mlp"
        else:
            eff_strategy = "amortized_spec_tlb"

        try:
            model, tokenizer, paged_layers, lut_pool, ple_off, manifest = load_nvm_cartridge(
                nvm_dir=cart_dir,
                device=self.device,
                dtype=torch.bfloat16,
                mode=eff_vm_mode,
                tlb_strategy=eff_strategy,
                page_storage=eff_storage,
                tlb_slots_override=eff_tlb_slots,
                use_phase_c_kernels=True,
                load_tokenizer=True,
            )
            self._apply_warm_tlb_profile(cart_dir, paged_layers)
            self._lossless_bf16_stats = compress_model_bf16_linears(model)

            draft_head: Optional[EagleLiteDraftHead] = None
            if _has_eagle_draft_head(cart_dir):
                draft_head = EagleLiteDraftHead.load_pretrained_nvm(
                    nvm_dir=cart_dir,
                    device=self.device,
                    dtype=torch.bfloat16,
                    lut_pool=lut_pool,
                )

            req_draft = draft_mode if draft_mode is not None else self.draft_mode
            eff_dflash_spec = dflash_model if dflash_model is not None else self.dflash_model_spec
            if dflash_model is not None:
                self.dflash_model_spec = dflash_model or None

            dflash_drafter: Optional[DFlash2DraftModule] = None
            if req_draft not in ("none", "mtp_only", "pld_only", "eagle_only"):
                cand_dflash = eff_dflash_spec
                if not cand_dflash:
                    if req_draft in ("dflash", "dflash_only"):
                        cand_dflash = resolve_default_dflash_repo(manifest.get("source_model", ""), cart_dir)
                    else:
                        for sub_df in ("dflash2", "dflash"):
                            loc_df = os.path.join(cart_dir, sub_df)
                            if os.path.isfile(os.path.join(loc_df, "config.json")) and os.path.isfile(
                                os.path.join(loc_df, "model.safetensors")
                            ):
                                cand_dflash = loc_df
                                break
                if cand_dflash:
                    self.set_bootstrap_state("loading", f"Loading DFlash2 block-diffusion drafter `{cand_dflash}`...")
                    dflash_drafter = DFlash2DraftModule.load_pretrained(
                        model_id_or_path=cand_dflash,
                        main_model=model,
                        device=self.device,
                        dtype=torch.bfloat16,
                        lut_pool=lut_pool,
                    )
                    runner_df = getattr(model, "_nvm_graph_runner", None)
                    if runner_df is not None:
                        runner_df.configure_aux_hidden_capture(
                            dflash_drafter.target_layer_ids,
                            hc_tap_mode=dflash_drafter.hc_tap_mode,
                        )

            keep_mtp_with_dflash = os.environ.get("TMMU_KEEP_MTP_WITH_DFLASH", "0").strip() == "1"
            need_mtp = req_draft == "mtp_only" or (
                req_draft not in ("none", "pld_only", "eagle_only", "dflash_only")
                and (dflash_drafter is None or keep_mtp_with_dflash)
            )
            native_mtp: Optional[NativeMTPModule] = None
            if (
                need_mtp
                and not NativeMTPModule.has_saved_mtp(cart_dir)
                and model.__class__.__name__ == "NemoChonkForConditionalGeneration"
                and os.environ.get("TMMU_NEMOCHONK_AUTO_FETCH_MTP", "1").strip().lower() not in ("0", "false", "off")
            ):
                try:
                    from runtime.nemochonk_mtp import fetch_and_compile_nemochonk_mtp_via_range

                    self.set_bootstrap_state("loading", f"Fetching & packing NemoChonk 3-token MTP weights for `{os.path.basename(cart_dir)}`...")
                    fetch_and_compile_nemochonk_mtp_via_range(
                        cartridge_dir=cart_dir,
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                except Exception as mtp_exc:
                    print(f"[TensorMMU] NemoChonk MTP auto-fetch skipped: {mtp_exc}", flush=True)
            if need_mtp and NativeMTPModule.has_saved_mtp(cart_dir):
                native_mtp = NativeMTPModule.load_from_cartridge(
                    cartridge_dir=cart_dir,
                    main_model=model,
                    lut_pool=lut_pool,
                    device=self.device,
                    dtype=torch.bfloat16,
                )

            lookahead_bank: Optional[LookaheadRouterBank] = None
            if is_moe and LookaheadRouterBank.has_saved_nvm(cart_dir):
                lookahead_bank = LookaheadRouterBank.load_pretrained_nvm(
                    nvm_dir=cart_dir,
                    device=self.device,
                    lut_pool=lut_pool,
                )
                lookahead_bank.attach_to_moe_layers(paged_layers)
                runner_init = getattr(model, "_nvm_graph_runner", None)
                if runner_init is not None:
                    runner_init.invalidate_graphs()

            if req_draft == "dflash_only" and dflash_drafter is None:
                eff_draft = "none"
            elif req_draft == "dflash" and dflash_drafter is None:
                eff_draft = "two_tier" if (native_mtp is not None or draft_head is not None) else "pld_only"
            elif req_draft == "mtp_only" and native_mtp is None:
                eff_draft = "none"
            elif req_draft in ("two_tier", "eagle_only") and draft_head is None and native_mtp is None and dflash_drafter is None:
                eff_draft = "pld_only" if req_draft == "two_tier" else "none"
            else:
                eff_draft = req_draft

            base_name = os.path.basename(cart_dir)
            model_id = _strip_cart_suffix(base_name)

            self.model = model
            self.tokenizer = tokenizer
            self.qwen4_formatter = Qwen4NativeChatFormatter.try_from_cartridge(cart_dir, hf_tokenizer=tokenizer)
            self.paged_layers = paged_layers
            self.lut_pool = lut_pool
            self.ple_offloader = ple_off
            self.manifest = manifest
            self.draft_head = draft_head
            self.native_mtp = native_mtp
            self.dflash_drafter = dflash_drafter
            self.lookahead_bank = lookahead_bank
            self.active_nvm_dir = cart_dir
            self.active_model_id = model_id
            self.vm_mode = eff_vm_mode
            first_layer = next(iter(paged_layers.values()), None)
            self.tlb_slots = int(first_layer.tlb_cache.tlb_slots) if first_layer is not None else 0
            self.initial_tlb_slots = self.tlb_slots
            self.tlb_strategy = eff_strategy
            self.page_storage = eff_storage
            self.draft_mode = eff_draft

            dflash_is_causal = bool(
                self.dflash_drafter is not None
                and all(getattr(lyr, "is_causal", True) for lyr in self.dflash_drafter.layers)
            )
            if (
                self.dflash_drafter is not None
                and self.draft_mode in ("dflash", "dflash_only", "two_tier")
                and self.dflash_adaptive
            ):
                if (
                    dflash_is_causal
                    and not os.environ.get("TMMU_DFLASH_BLOCK_SIZE", "").strip()
                    and self.dflash_drafter.block_size < 12
                ):
                    self.dflash_drafter.set_block_size(12)
                ladder_m = [b for b in (6, 8, 10, 12, 14, 16) if b <= self.dflash_drafter.block_size]
                if self.dflash_drafter.block_size not in ladder_m:
                    ladder_m.append(self.dflash_drafter.block_size)
                warm_m_list = [1, *sorted(ladder_m)]
            elif self.dflash_drafter is not None and self.draft_mode in ("dflash", "dflash_only", "two_tier"):
                warm_m_list = [1, self.dflash_drafter.block_size]
            else:
                warm_m_list = [1, 2, 3, 4] if self.draft_mode != "none" else [1]
            self.set_bootstrap_state("loading", f"Capturing initial M={warm_m_list} CUDA Graphs for `{model_id}`...")
            with torch.no_grad():
                w_ids = torch.tensor([[1, 2]], dtype=torch.long, device=self.device)
                w_out = self.model(input_ids=w_ids, attention_mask=torch.ones_like(w_ids), use_cache=True)
                runner_warm = getattr(self.model, "_nvm_graph_runner", None)
                if runner_warm is not None and runner_warm.is_supported:
                    env_warm_cap = os.environ.get("TMMU_WARM_KV_CAP", "").strip()
                    warm_cap = int(env_warm_cap) if env_warm_cap else 4096
                    if runner_warm.bind_prefill_cache(
                        w_out.past_key_values, seq_len=2, max_total_len=max(32768, warm_cap), min_init_cap=warm_cap
                    ):
                        runner_warm.ensure_captured(warm_m_list)
                if self.dflash_drafter is not None and torch.cuda.is_available() and str(self.device).startswith("cuda"):
                    self.dflash_drafter.ensure_kv_capacity(4096)
                    if self.dflash_drafter.dtype == torch.bfloat16:
                        self.dflash_drafter._capture_draft_graph()
                        for t_c in range(1, self.dflash_drafter.block_size + 1):
                            if t_c not in self.dflash_drafter._commit_plans:
                                self.dflash_drafter._capture_commit_graph(t_c)
                del w_out
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            for mlp in self.paged_layers.values():
                mlp.reset_telemetry(clear_tlb=False)

            # Optional zero-recompile VisionSidecar (loads AFTER warm KV/graph capture so `auto` sees true steady VRAM!)
            self.set_bootstrap_state("loading", f"Checking multimodal vision encoder for `{model_id}`...")
            self.vision_sidecar = VisionSidecar.try_load(
                model=model,
                cartridge_dir=cart_dir,
                manifest=manifest,
                device=self.device,
                dtype=torch.bfloat16,
            )

            self.set_bootstrap_state("ready", f"Serving `{model_id}`", progress_pct=100.0)
            return self.status_dict()
        except Exception as exc:
            self.set_bootstrap_state("failed", detail=str(exc), error=str(exc))
            raise

    def update_runtime_config(
        self,
        vm_mode: Optional[str] = None,
        tlb_slots: Optional[int] = None,
        tlb_strategy: Optional[str] = None,
        draft_mode: Optional[str] = None,
        confidence_gated_moe: Optional[bool] = None,
        dflash_block_size: Optional[int] = None,
        dflash_adaptive: Optional[bool] = None,
        mtp_warm_k: Optional[int] = None,
        gdn_in_proj_dtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Dynamically resizes GPU TLB slots or switches strategies/precisions without reloading weights."""
        runner = getattr(self.model, "_nvm_graph_runner", None) if self.model is not None else None
        if gdn_in_proj_dtype is not None and self.model is not None:
            hot_quantize_model_gdn_in_proj(
                self.model,
                quant_mode=str(gdn_in_proj_dtype),
                lut_pool=getattr(self, "lut_pool", None),
            )
        if tlb_strategy is not None:
            for m in self.paged_layers.values():
                m.set_tlb_strategy(tlb_strategy)
            self.tlb_strategy = tlb_strategy
            if runner is not None:
                runner.invalidate_graphs()

        if vm_mode is not None or tlb_slots is not None:
            target_mode = vm_mode or self.vm_mode
            for m in self.paged_layers.values():
                m.set_mode(target_mode, tlb_slots_override=tlb_slots)
            moe_sub = {k: v for k, v in self.paged_layers.items() if isinstance(v, SparseMoETLBExperts)}
            if moe_sub:
                auto_configure_moe_l2_zero_copy(moe_sub)
            self.vm_mode = target_mode
            first_layer = next(iter(self.paged_layers.values()), None)
            self.tlb_slots = int(first_layer.tlb_cache.tlb_slots) if first_layer is not None else 0
            if runner is not None:
                runner.invalidate_graphs()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if draft_mode is not None:
            if draft_mode == "dflash_only" and self.dflash_drafter is None:
                self.draft_mode = "none"
            elif draft_mode == "dflash" and self.dflash_drafter is None:
                self.draft_mode = "two_tier" if (self.native_mtp is not None or self.draft_head is not None) else "pld_only"
            elif draft_mode == "mtp_only" and self.native_mtp is None:
                self.draft_mode = "none"
            elif (
                draft_mode in ("two_tier", "eagle_only")
                and self.draft_head is None
                and self.native_mtp is None
                and self.dflash_drafter is None
            ):
                self.draft_mode = "pld_only" if draft_mode == "two_tier" else "none"
            else:
                self.draft_mode = draft_mode

        if confidence_gated_moe is not None:
            self.confidence_gated_moe = bool(confidence_gated_moe)

        if dflash_adaptive is not None:
            self.dflash_adaptive = bool(dflash_adaptive)
            os.environ["TMMU_DFLASH_ADAPTIVE"] = "1" if self.dflash_adaptive else "0"
            if (
                self.dflash_adaptive
                and dflash_block_size is None
                and self.dflash_drafter is not None
                and self.dflash_drafter.block_size < 12
            ):
                self.dflash_drafter.set_block_size(12)

        if dflash_block_size is not None:
            new_bs = max(2, min(MAX_FUSED_DECODE_TOKENS, int(dflash_block_size)))
            os.environ["TMMU_DFLASH_BLOCK_SIZE"] = str(new_bs)
            if self.dflash_drafter is not None:
                self.dflash_drafter.set_block_size(new_bs)
            if dflash_adaptive is None:
                self.dflash_adaptive = False
                os.environ["TMMU_DFLASH_ADAPTIVE"] = "0"

        if mtp_warm_k is not None:
            new_k = max(1, min(MAX_FUSED_DECODE_TOKENS - 1, int(mtp_warm_k)))
            os.environ["TMMU_MTP_WARM_K"] = str(new_k)

        return self.status_dict()

    def reclaim_vram_under_pressure(
        self,
        level: int = 1,
        reason: str = "oom",
        preserve_graph_runner: bool = False,
    ) -> Dict[str, Any]:
        """Escalating MMU VRAM pressure relief so requests recover transparently instead of failing with CUDA OOM.

        - Level 1: Releases oversized MoE prefill scratch buffers, stale CUDA-Graph private pools/KV slabs
          (unless `preserve_graph_runner=True`), and defragments the PyTorch CUDA allocator.
        - Level 2: Level 1 + dynamically shrinks GPU MoE L1 TLB slots by ~35% (evicted experts seamlessly stay
          mapped in Zero-Copy L2 pinned RAM), freeing ~1–2.5 GiB of VRAM without reloading weights.
        - Level 3+: Level 1 + halves remaining GPU MoE L1 TLB slots down to the minimum viable floor
          (`max(8, top_k)`) and offloads any GPU-resident `VisionSidecar` to CPU on-demand mode.
        """
        dev = torch.device(self.device)
        is_cuda = dev.type == "cuda" and torch.cuda.is_available()
        free_before_mb = 0.0
        if is_cuda:
            try:
                free_before_mb = torch.cuda.mem_get_info(dev)[0] / (1024.0 ** 2)
            except Exception:
                free_before_mb = 0.0

        actions: List[str] = []

        # 1. Release oversized shared MoE prefill scratch buffers (~100–400 MiB)
        if is_cuda:
            try:
                from runtime.moe_tlb_kernels import get_shared_moe_workspace

                ws = get_shared_moe_workspace(dev)
                if int(ws.prefill_out_f32.numel()) > 0:
                    ws.prefill_out_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
                    actions.append("ws_prefill_out")
                if int(ws.prefill_wina_stage.numel()) > 0:
                    ws.prefill_wina_stage = torch.empty((0,), dtype=torch.uint8, device=dev)
                    actions.append("ws_prefill_wina")
                if int(ws.prefill_tc_bf16.numel()) > 0:
                    ws.prefill_tc_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=dev)
                    actions.append("ws_prefill_tc")
                if int(ws.prefill_page_stage.numel()) > 0:
                    ws.prefill_page_stage = torch.empty((0,), dtype=torch.uint8, device=dev)
                    actions.append("ws_prefill_page")
            except Exception:
                pass

        # 2. Release stale CUDA-Graph private pools & static KV slabs when safe
        runner = getattr(self.model, "_nvm_graph_runner", None) if self.model is not None else None
        if runner is not None:
            if not preserve_graph_runner:
                try:
                    runner.release()
                    actions.append("graph_runner_release")
                except Exception:
                    pass
            else:
                try:
                    runner.invalidate_graphs()
                    actions.append("graph_invalidate")
                except Exception:
                    pass

        # 3. Level 2+: Dynamic MMU L1 TLB slot shrink (keep evicted experts fast in L2 Zero-Copy RAM)
        old_slots = int(self.tlb_slots or 0)
        new_slots = old_slots
        if level >= 2 and self.paged_layers:
            moe_sub = {k: v for k, v in self.paged_layers.items() if isinstance(v, SparseMoETLBExperts)}
            if moe_sub:
                first_moe = next(iter(moe_sub.values()))
                cur_slots = int(getattr(first_moe.tlb_cache, "tlb_slots", 0) or 0)
                top_k = int(getattr(first_moe, "top_k", 8) or 8)
                min_floor = max(8, top_k)
                if cur_slots > min_floor:
                    if level == 2:
                        target_slots = max(min_floor, min(cur_slots - 1, int(cur_slots * 0.65)))
                    else:
                        target_slots = max(min_floor, min(cur_slots - 1, cur_slots // 2))
                    if target_slots < cur_slots:
                        try:
                            for m in moe_sub.values():
                                m.set_mode("vm_paged", tlb_slots_override=target_slots)
                            auto_configure_moe_l2_zero_copy(moe_sub)
                            self.vm_mode = "vm_paged"
                            self.tlb_slots = int(first_moe.tlb_cache.tlb_slots)
                            new_slots = self.tlb_slots
                            if runner is not None:
                                runner.invalidate_graphs()
                            actions.append(f"tlb_slots:{cur_slots}->{new_slots}")
                        except Exception as exc:
                            print(f"[TensorMMU][MMU-Reclaim] TLB shrink failed: {exc}", flush=True)

        # 4. Level 3+: Offload GPU-resident VisionSidecar to CPU on-demand mode (~1.1 GiB)
        if level >= 3 and self.vision_sidecar is not None and not self.vision_sidecar.offload_to_cpu:
            try:
                self.vision_sidecar.visual.to("cpu")
                if self.vision_sidecar.embed_vision is not None:
                    self.vision_sidecar.embed_vision.to("cpu")
                if self.vision_sidecar.audio_tower is not None:
                    self.vision_sidecar.audio_tower.to("cpu")
                if self.vision_sidecar.embed_audio is not None:
                    self.vision_sidecar.embed_audio.to("cpu")
                self.vision_sidecar.offload_to_cpu = True
                actions.append("vision_offload_cpu")
            except Exception:
                pass

        # 5. GC + CUDA allocator cache flush
        gc.collect()
        if is_cuda:
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass
            torch.cuda.empty_cache()

        free_after_mb = 0.0
        if is_cuda:
            try:
                free_after_mb = torch.cuda.mem_get_info(dev)[0] / (1024.0 ** 2)
            except Exception:
                free_after_mb = 0.0

        freed_mb = max(0.0, free_after_mb - free_before_mb)
        self.vram_pressure_reclaims += 1
        info: Dict[str, Any] = {
            "level": int(level),
            "reason": str(reason),
            "free_before_mb": round(free_before_mb, 1),
            "free_after_mb": round(free_after_mb, 1),
            "freed_mb": round(freed_mb, 1),
            "tlb_slots_before": old_slots,
            "tlb_slots_after": new_slots,
            "actions": actions,
            "ts": round(time.time(), 2),
        }
        self.last_vram_reclaim = info
        print(
            f"[TensorMMU][MMU-Reclaim L{level}] reason={reason} | "
            f"free {free_before_mb:.1f} -> {free_after_mb:.1f} MiB (+{freed_mb:.1f} MiB) | "
            f"actions={','.join(actions) or 'empty_cache'}",
            flush=True,
        )
        return info

    def status_dict(self) -> Dict[str, Any]:
        alloc_mb = float(torch.cuda.memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        first_layer = next(iter(self.paged_layers.values()), None)
        max_pages = int(getattr(first_layer, "num_experts", None) or getattr(first_layer, "num_pages", 0))
        l2_slots = int(getattr(first_layer.tlb_cache, "l2_slots", 0)) if first_layer is not None else 0
        l2_wina_active = bool(first_layer is not None and getattr(first_layer.tlb_cache, "l2_wina_dev_ptr", 0) != 0)
        l2_wina_ratio = (
            float(getattr(first_layer.tlb_cache, "wina_keep_ratio", 1.0)) if l2_wina_active else 1.0
        )
        l2_wina_bits = (
            int(getattr(first_layer.tlb_cache.wina_layout, "bits", 4))
            if (l2_wina_active and getattr(first_layer.tlb_cache, "wina_layout", None) is not None)
            else 4
        )
        cold_drop_weight = (
            float(getattr(first_layer, "cold_drop_weight", 0.0)) if first_layer is not None else 0.0
        )
        l2_ram_gb = round(
            sum(getattr(m.tlb_cache, "total_l2_pinned_ram_bytes", 0) for m in self.paged_layers.values()) / (1024 ** 3),
            3,
        )
        all_mapped = bool(
            self.paged_layers
            and all(getattr(m.tlb_cache, "all_experts_mapped", False) for m in self.paged_layers.values())
        )
        runner = getattr(self.model, "_nvm_graph_runner", None) if self.model is not None else None
        graph_mode = runner.active_graph_mode if runner is not None else "disabled"
        return {
            "engine": "tensormmu",
            "status": self.lifecycle_state,
            "ready": self.is_ready,
            "lifecycle_detail": self.lifecycle_detail,
            "lifecycle_progress_pct": self.lifecycle_progress_pct,
            "lifecycle_error": self.lifecycle_error,
            "uptime_s": round(time.time() - self.started_at_ts, 1),
            "active_model": self.active_model_id,
            "nvm_dir": self.active_nvm_dir,
            "format_version": self.manifest.get("format_version", "unknown"),
            "source_model": self.manifest.get("source_model", ""),
            "patches": self.manifest.get("patches", []),
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_allocated_mb": round(alloc_mb, 2),
            "cuda_peak_mb": round(peak_mb, 2),
            "vm_mode": self.vm_mode,
            "tlb_slots": self.tlb_slots,
            "initial_tlb_slots": self.initial_tlb_slots,
            "vram_pressure_reclaims": self.vram_pressure_reclaims,
            "last_vram_reclaim": self.last_vram_reclaim,
            "l2_slots": l2_slots,
            "l2_wina_active": l2_wina_active,
            "l2_wina_ratio": l2_wina_ratio,
            "l2_wina_bits": l2_wina_bits,
            "prefill_l2_keep_ratio": round(
                float(getattr(next(iter(self.paged_layers.values()), None), "prefill_l2_keep_ratio", 1.0)), 3
            ),
            "cold_drop_weight": cold_drop_weight,
            "prefix_cache_entries": self.radix_cache.num_checkpoints,
            "prefix_cache_ram_mb": round(self.radix_cache.total_bytes / (1024 ** 2), 1),
            "radix_cache": self.radix_cache.telemetry_dict(),
            "multi_agent_batcher": (
                self.batch_scheduler.telemetry_dict() if self.batch_scheduler is not None else None
            ),
            "l2_ram_gb": l2_ram_gb,
            "all_experts_mapped": all_mapped,
            "cuda_graph_mode": graph_mode,
            "kv_cache_dtype": get_kv_cache_dtype(),
            "gdn_in_proj_dtype": get_gdn_in_proj_dtype(),
            "lossless_bf16": getattr(self, "_lossless_bf16_stats", {"mode": get_lossless_bf16_mode()}),
            "max_pages_per_layer": max_pages,
            "tlb_strategy": self.tlb_strategy,
            "page_storage": self.page_storage,
            "draft_mode": self.draft_mode,
            "default_max_tokens": self.default_max_tokens,
            "default_thinking_budget": self.default_thinking_budget,
            "has_eagle_draft_head": self.draft_head is not None,
            "has_native_mtp": self.native_mtp is not None,
            "has_dflash2": self.dflash_drafter is not None,
            "dflash_model": self.dflash_drafter.source_id if self.dflash_drafter is not None else None,
            "vision": (
                self.vision_sidecar.telemetry_dict()
                if self.vision_sidecar is not None
                else {"enabled": False}
            ),
            "audio": (
                self.vision_sidecar.audio_telemetry_dict()
                if self.vision_sidecar is not None
                else {"enabled": False}
            ),
            "dflash_block_size": self.dflash_drafter.block_size if self.dflash_drafter is not None else None,
            "dflash_adaptive": self.dflash_adaptive,
            "max_fused_decode_tokens": MAX_FUSED_DECODE_TOKENS,
            "mtp_warm_k": max(1, min(MAX_FUSED_DECODE_TOKENS - 1, int(os.environ.get("TMMU_MTP_WARM_K", "2").strip() or "2"))),
            "has_lookahead_bank": self.lookahead_bank is not None,
            "has_qwen4_native_encoder": self.qwen4_formatter is not None,
            "confidence_gated_moe": self.confidence_gated_moe,
            "hardware_fit": self.fit_assessment.to_dict() if self.fit_assessment is not None else None,
            "requests_served": self.requests_served,
            "total_emitted_tokens": self.total_emitted_tokens,
            "last_request_telemetry": self.last_request_telemetry,
        }

    def format_chat_prompt_ids(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[torch.Tensor, bool]:
        """Formats `messages` + optional `tools` into token IDs; returns `(prompt_ids_gpu, tools_active)`."""
        self._last_shared_prefix_len = 0
        norm_tools, forced_instr = normalize_openai_tools(tools, tool_choice=tool_choice)
        norm_msgs = normalize_chat_messages_with_tools(messages, forced_tool_instruction=forced_instr)

        if self.qwen4_formatter is not None:
            tok_ids, sys_prefix_len = self.qwen4_formatter.encode_chat_prompt(
                norm_msgs,
                norm_tools,
                enable_thinking=bool(enable_thinking),
                reasoning_effort=reasoning_effort,
            )
            if sys_prefix_len >= _PREFIX_CACHE_MIN_TOKENS and len(tok_ids) > sys_prefix_len:
                self._last_shared_prefix_len = sys_prefix_len
            prompt_ids_cpu = torch.tensor([tok_ids], dtype=torch.long)
            return prompt_ids_cpu, bool(norm_tools)

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            tpl_kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": bool(enable_thinking),
            }
            if norm_tools:
                tpl_kwargs["tools"] = norm_tools

            try:
                prompt_str = self.tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs)
            except TypeError:
                tpl_kwargs.pop("enable_thinking", None)
                try:
                    prompt_str = self.tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs)
                except TypeError:
                    tpl_kwargs.pop("tools", None)
                    prompt_str = self.tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs)

            if norm_tools:
                prompt_str = inject_post_tools_format_guard(prompt_str)

            prompt_ids_cpu = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids

            u_pos = prompt_str.find("<|im_start|>user")
            if u_pos == -1:
                u_pos = prompt_str.find("<|turn>user")
            if u_pos > 0:
                sys_ids = self.tokenizer(prompt_str[:u_pos], add_special_tokens=False).input_ids
                if len(sys_ids) >= _PREFIX_CACHE_MIN_TOKENS and int(prompt_ids_cpu.shape[1]) > len(sys_ids):
                    if prompt_ids_cpu[0, : len(sys_ids)].tolist() == sys_ids:
                        self._last_shared_prefix_len = len(sys_ids)

            return prompt_ids_cpu, bool(norm_tools)

        lines = [f"{m['role'].capitalize()}: {m.get('content', '')}" for m in norm_msgs]
        lines.append("Assistant:")
        return self.tokenizer("\n".join(lines), return_tensors="pt").input_ids, False

    def prepare_chat_prompt(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[torch.Tensor, bool, Optional[MultimodalPrefillBundle]]:
        """Formats text-only or multimodal chat messages; returns `(prompt_ids_gpu, tools_active, multimodal_bundle)`."""
        if not messages_have_images(messages):
            prompt_ids, tools_active = self.format_chat_prompt_ids(
                messages,
                tools=tools,
                tool_choice=tool_choice,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            return prompt_ids, tools_active, None

        if self.vision_sidecar is None:
            raise ValueError(
                "Received image inputs, but no VisionSidecar is active for this cartridge "
                "(ensure the cartridge is a VLM and TMMU_ENABLE_VISION!=0)."
            )

        self._last_shared_prefix_len = 0
        norm_tools, forced_instr = normalize_openai_tools(tools, tool_choice=tool_choice)
        eff_msgs = [dict(m) for m in messages]
        if forced_instr:
            if eff_msgs and eff_msgs[0].get("role") == "system":
                sys_c = eff_msgs[0].get("content")
                if isinstance(sys_c, str):
                    eff_msgs[0]["content"] = f"{sys_c}\n\n{forced_instr}".strip()
                elif isinstance(sys_c, list):
                    eff_msgs[0]["content"] = [*sys_c, {"type": "text", "text": f"\n\n{forced_instr}"}]
            else:
                eff_msgs.insert(0, {"role": "system", "content": forced_instr})

        bundle = self.vision_sidecar.encode_multimodal_prompt(
            messages=eff_msgs,
            enable_thinking=bool(enable_thinking),
            tools=norm_tools or None,
        )
        return bundle.input_ids, bool(norm_tools), bundle

    def _resolve_thought_open_token_ids(self) -> Set[int]:
        """Returns token IDs that explicitly open a thinking block (`<think>`, `<|channel>`, `<|channel>thought`)."""
        out: Set[int] = set()
        if self.tokenizer is not None and hasattr(self.tokenizer, "convert_tokens_to_ids"):
            unk = getattr(self.tokenizer, "unk_token_id", -1)
            for tok_str in ("<think>", "[THINK]", "<|channel>", "<|channel>thought"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    out.add(int(tid))
        return out

    def _resolve_tool_open_token_ids(self) -> Set[int]:
        """Returns special token IDs that open a tool call (`<tool_call>`, `<|tool_call>`)."""
        out: Set[int] = set()
        if self.tokenizer is not None and hasattr(self.tokenizer, "convert_tokens_to_ids"):
            unk = getattr(self.tokenizer, "unk_token_id", -1)
            for tok_str in ("<tool_call>", "<|tool_call>", "[TOOL_CALLS]"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    out.add(int(tid))
        return out

    def _prompt_opens_thought_block(self, prompt_ids: torch.Tensor) -> bool:
        """True iff the rendered prompt suffix actually ends inside an open `<think>` or `<|channel>thought` block."""
        if self.tokenizer is None or prompt_ids.numel() == 0:
            return False
        tail_ids = prompt_ids.reshape(-1)[-8:].tolist()
        tail_txt = self.tokenizer.decode(tail_ids, skip_special_tokens=False).rstrip()
        return tail_txt.endswith("<think>") or tail_txt.endswith("[THINK]") or tail_txt.endswith("<|channel>thought")

    def _resolve_thought_close_spec(self, enable_thinking: bool) -> Tuple[Optional[int], List[int]]:
        """Returns `(thought_end_token_id, force_close_token_ids)` for Gemma 4 or Qwen3-Next thinking budgets."""
        if not enable_thinking or self.tokenizer is None:
            return None, []
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            unk = getattr(self.tokenizer, "unk_token_id", -1)
            cid = self.tokenizer.convert_tokens_to_ids("<channel|>")
            if isinstance(cid, int) and cid >= 0 and cid != unk:
                close_ids = self.tokenizer.encode("\n<channel|>", add_special_tokens=False)
                return cid, (close_ids if close_ids else [cid])
            tid = self.tokenizer.convert_tokens_to_ids("</think>")
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                if self.qwen4_formatter is not None:
                    nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
                    return tid, ([*nl_ids, int(tid)] if nl_ids else [int(tid)])
                close_ids = self.tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
                return tid, (close_ids if close_ids else [tid])
            mid = self.tokenizer.convert_tokens_to_ids("[/THINK]")
            if isinstance(mid, int) and mid >= 0 and mid != unk:
                return int(mid), [int(mid)]
        return None, []

    def _resolve_tool_stop_token_ids(self, tools_active: bool) -> Set[int]:
        """Adds Gemma-4 `<|tool_response>` token ID to EOS when tools are active so it stops right after `<tool_call|>`."""
        extra: Set[int] = set()
        if not tools_active or self.tokenizer is None:
            return extra
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            unk = getattr(self.tokenizer, "unk_token_id", -1)
            tr_id = self.tokenizer.convert_tokens_to_ids("<|tool_response>")
            if isinstance(tr_id, int) and tr_id >= 0 and tr_id != unk:
                extra.add(int(tr_id))
        return extra

    @torch.no_grad()
    def generate_streaming_sync(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = DEFAULT_AGENT_MAX_TOKENS,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        stop_strings: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        enable_thinking: bool = False,
        thinking_token_budget: Optional[int] = None,
        tools_active: bool = False,
        shared_prefix_len: Optional[int] = None,
        admit_prefix_cache: bool = True,
        freeze_l1_promotion: bool = False,
        mtp_draft_k: Optional[int] = None,
        mtp_min_conf: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        on_step_tokens: Optional[Callable[[List[int]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        multimodal_bundle: Optional[MultimodalPrefillBundle] = None,
    ) -> Tuple[SpeculativeDecodeStats, str]:
        """Executes lossless greedy (`temperature == 0`) or stochastic (`temperature > 0`) speculative VM generation."""
        assert self.model is not None and self.tokenizer is not None
        self.model.eval()
        dev = torch.device(self.device)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.device != dev:
            prompt_ids = prompt_ids.to(dev)

        eos_ids, _ = resolve_eos_token_ids(self.tokenizer)
        eos_ids = set(eos_ids) | self._resolve_tool_stop_token_ids(tools_active)

        thought_end_id, force_close_ids = self._resolve_thought_close_spec(enable_thinking)
        thought_open_ids = self._resolve_thought_open_token_ids() if enable_thinking else set()
        tool_open_ids = self._resolve_tool_open_token_ids() if tools_active else set()
        eff_think_budget = (
            int(thinking_token_budget)
            if thinking_token_budget is not None
            else (self.default_thinking_budget if enable_thinking else 0)
        )
        still_thinking = bool(
            enable_thinking
            and thought_end_id is not None
            and eff_think_budget > 0
            and self._prompt_opens_thought_block(prompt_ids)
        )

        use_fast_greedy_spec = (
            (float(temperature) <= 1e-5)
            and (float(repetition_penalty) == 1.0)
            and (float(presence_penalty) == 0.0)
            and (float(frequency_penalty) == 0.0)
        )
        loop_guard_enabled = os.environ.get("TMMU_LOOP_GUARD", "1").strip().lower() not in ("0", "false", "no", "off")
        loop_forced_close = False
        loop_force_close_now = False
        allow_stochastic_spec = os.environ.get("TMMU_DISABLE_STOCHASTIC_SPEC", "").strip() != "1"
        spec_enabled = (self.draft_mode != "none") and (use_fast_greedy_spec or allow_stochastic_spec)
        eff_draft_mode = self.draft_mode if spec_enabled else "none"

        lm_head_ref = getattr(self.model, "lm_head", None)
        model_vocab_sz = int(
            getattr(lm_head_ref, "out_features", 0)
            or getattr(getattr(self.model, "config", None), "vocab_size", 0)
            or len(self.tokenizer)
        )
        grammar_tracker = JsonGrammarTracker.from_openai_response_format(
            response_format,
            tokenizer=self.tokenizer,
            eos_ids=eos_ids,
            vocab_size=model_vocab_sz,
        )

        gen_helper = SpeculativeVMGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            phase_b_mlps=self.paged_layers,
            draft_head=self.draft_head if eff_draft_mode in ("two_tier", "eagle_only") else None,
            pld_drafter=self.pld_drafter,
            draft_mode=eff_draft_mode,
            max_draft_tokens=3,
            pld_long_draft_tokens=4,
            confidence_gated_moe=self.confidence_gated_moe,
        )
        for mlp in self.paged_layers.values():
            if mlp.mode == "vm_paged" and mlp.tlb_strategy == "speculative_tlb":
                mlp.set_tlb_strategy("amortized_spec_tlb")

        eff_s0_conf, eff_lt_conf, eff_s0_marg, eff_lt_marg, eff_min_cum, allow_2gram_pld = (
            gen_helper._resolve_moe_draft_gates()
        )

        gen_rng: Optional[torch.Generator] = None
        if seed is not None:
            gen_rng = torch.Generator(device=dev)
            gen_rng.manual_seed(int(seed))

        stop_list = [s for s in (stop_strings or []) if s]
        max_new_tokens = max(1, int(max_new_tokens))

        embed_fn = self.model.get_input_embeddings()
        hook = _LMHeadInputCaptureHook(self.model.lm_head)
        finish_reason = "length"

        prompt_list = prompt_ids[0].tolist()
        radix_prompt_list = (
            list(multimodal_bundle.radix_key_ids)
            if (multimodal_bundle is not None and len(multimodal_bundle.radix_key_ids) == len(prompt_list))
            else prompt_list
        )
        rope_delta = int(multimodal_bundle.rope_delta) if multimodal_bundle is not None else 0
        prefix_reused_tokens = 0
        dflash_hooks: Optional[_DFlashTargetTapHooks] = None

        if freeze_l1_promotion:
            for mlp in self.paged_layers.values():
                if hasattr(mlp.tlb_cache, "set_freeze_l1_promotion"):
                    mlp.tlb_cache.set_freeze_l1_promotion(True)

        try:
            t_start = time.perf_counter()
            p_mask = torch.ones_like(prompt_ids, dtype=torch.long, device=dev)
            base_trunk = getattr(self.model, "model", None)
            lm_head_mod = getattr(self.model, "lm_head", None)
            dflash_active = (
                self.dflash_drafter is not None
                and spec_enabled
                and eff_draft_mode in ("dflash", "dflash_only", "two_tier")
            )
            mtp_active = (
                self.native_mtp is not None
                and not dflash_active
                and spec_enabled
                and eff_draft_mode in ("two_tier", "mtp_only")
            )
            if dflash_active and self.dflash_drafter is not None:
                dflash_hooks = _DFlashTargetTapHooks(self.model, self.dflash_drafter)
            prefill_cancelled = False
            block_dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None
            if base_trunk is not None and lm_head_mod is not None:
                seq_len_p = int(prompt_ids.shape[1])
                prefill_chunk = 1024 if seq_len_p > 32768 else (2048 if seq_len_p > 20480 else 4096)
                cpu_dev = torch.device("cpu")
                hit_entry = self._find_best_prefix_entry(
                    radix_prompt_list,
                    require_dflash=dflash_active,
                    require_mtp=mtp_active,
                )
                start_offset = 0
                pkv = None
                h_prev_tail_gpu: Optional[torch.Tensor] = None
                hit_mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                hit_dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None

                if hit_entry is not None:
                    start_offset = hit_entry.matched_len
                    prefix_reused_tokens = start_offset
                    pkv = hit_entry.materialize_pkv(dev)
                    h_prev_tail_gpu = hit_entry.h_tail_cpu.to(device=dev)
                    hit_mtp_kv_cpu = hit_entry.mtp_kv_cpu
                    hit_dflash_kv_cpu = hit_entry.dflash_kv_cpu

                # If this prompt exceeds the pre-allocated CUDA-Graph KV slab (or free VRAM is tight before a cold prefill),
                # release the stale static KV slab BEFORE `base_trunk` runs (`bind_prefill_cache` reallocates it afterward anyway!).
                runner_pre = (
                    None
                    if getattr(self.model, "_disable_cuda_graphs", False)
                    else getattr(self.model, "_nvm_graph_runner", None)
                )
                if runner_pre is not None and runner_pre.max_seq_cap > 0 and dev.type == "cuda":
                    need_pre_release = (seq_len_p + 256) > runner_pre.max_seq_cap
                    if not need_pre_release and (seq_len_p - start_offset) >= 512:
                        try:
                            free_vram_b, _ = torch.cuda.mem_get_info(dev)
                            need_pre_release = int(free_vram_b) < 2200 * (1024 ** 2)
                        except Exception:
                            pass
                    if need_pre_release:
                        if getattr(runner_pre, "vmm_enabled", False) and (
                            int(getattr(runner_pre, "virtual_seq_cap", 0)) == 0
                            or (seq_len_p + 256) <= int(getattr(runner_pre, "virtual_seq_cap", 0))
                        ):
                            runner_pre.trim_physical_kv(0)
                        else:
                            runner_pre.release()
                        torch.cuda.empty_cache()

                # Proactively adapt prefill chunk size to true reusable VRAM (OS free + PyTorch reserved-but-unallocated
                # pool) so tight GPUs avoid 512-tok thrashing of L2 PCIe experts while still preventing activation OOMs.
                if dev.type == "cuda" and torch.cuda.is_available():
                    try:
                        os_free_b = torch.cuda.mem_get_info(dev)[0]
                        py_cached_b = max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
                        avail_now_mb = (os_free_b + py_cached_b) / (1024.0 ** 2)
                        if avail_now_mb < 768.0:
                            prefill_chunk = min(prefill_chunk, 256)
                        elif avail_now_mb < 1536.0:
                            prefill_chunk = min(prefill_chunk, 512)
                        elif avail_now_mb < 2560.0:
                            prefill_chunk = min(prefill_chunk, 1024)
                        elif avail_now_mb < 4096.0:
                            prefill_chunk = min(prefill_chunk, 2048)
                    except Exception:
                        pass

                if mtp_active:
                    assert self.native_mtp is not None
                    self.native_mtp.prepare_streaming_prefill(
                        total_prompt_len=seq_len_p,
                        start_offset=start_offset,
                        kv_cpu_snap=hit_mtp_kv_cpu,
                    )
                if dflash_active:
                    assert self.dflash_drafter is not None
                    self.dflash_drafter.prepare_streaming_prefill(
                        total_prompt_len=seq_len_p,
                        start_offset=start_offset,
                        kv_cpu_snap=hit_dflash_kv_cpu,
                    )

                has_vm_paged_l2 = any(getattr(mlp, "mode", None) == "vm_paged" for mlp in self.paged_layers.values())
                eff_shared_len = self._last_shared_prefix_len if shared_prefix_len is None else int(shared_prefix_len)
                radix_blk_toks = max(128, int(os.environ.get("TMMU_RADIX_BLOCK_TOKENS", "256").strip() or "256"))
                if has_vm_paged_l2:
                    radix_blk_toks = max(radix_blk_toks, prefill_chunk)
                ckpt_schedule: List[Tuple[int, bool]] = (
                    compute_radix_prefill_checkpoints(
                        start_offset=start_offset,
                        seq_len_p=seq_len_p,
                        shared_prefix_len=eff_shared_len,
                        min_tokens=self.radix_cache.min_tokens,
                        base_block_tokens=radix_blk_toks,
                    )
                    if admit_prefix_cache
                    else []
                )
                ckpt_cursor = 0
                pending_interior_ckpts: List[
                    Tuple[int, bool, Any, torch.Tensor, Optional[Tuple[int, int, torch.Tensor, torch.Tensor]]]
                ] = []

                rolling_tail: Optional[torch.Tensor] = h_prev_tail_gpu
                # For Qwen4Exp MTP, capture 4-stream pre-mixer hidden states (`[1, T, hc*D]`) via a lightweight pre-hook!
                mtp_is_q4 = bool(mtp_active and self.native_mtp is not None and getattr(self.native_mtp, "is_qwen4_exp", False))
                rolling_mtp_tail: Optional[torch.Tensor] = None
                _q4_mixer_cap: List[Optional[torch.Tensor]] = [None]
                _q4_mixer_hook: Any = None
                if mtp_is_q4:
                    lm_inner = getattr(base_trunk, "language_model", base_trunk)
                    hc_mixer_mod = getattr(lm_inner, "hyper_connection_mixer", None)
                    if hc_mixer_mod is not None:
                        def _cap_pre_mixer(_m: Any, args: Tuple[Any, ...]) -> None:
                            if args and isinstance(args[0], torch.Tensor):
                                _q4_mixer_cap[0] = args[0].detach()
                        _q4_mixer_hook = hc_mixer_mod.register_forward_pre_hook(_cap_pre_mixer)

                use_unpadded_causal = int(prompt_ids.shape[0]) == 1
                _txt_cfg_p = getattr(getattr(self.model, "config", None), "text_config", getattr(self.model, "config", None))
                num_attn_heads_p = max(1, int(getattr(_txt_cfg_p, "num_attention_heads", 16) or 16))
                _attn_impl_p = str(getattr(_txt_cfg_p, "_attn_implementation", None) or "eager").lower()
                _is_sdpa_p = _attn_impl_p in ("sdpa", "flash_attention_2", "flash_attention_3")
                prefill_chunk_lens: List[int] = []
                prefill_trunk_ms = 0.0
                prefill_dflash_ms = 0.0
                prefill_radix_save_ms = 0.0
                try:
                    for _prefill_attempt in range(4):
                        p_start = start_offset
                        ckpt_cursor = 0
                        pending_interior_ckpts = []
                        rolling_tail = h_prev_tail_gpu
                        rolling_mtp_tail = None
                        prefill_chunk_lens = []
                        prefill_trunk_ms = 0.0
                        prefill_dflash_ms = 0.0
                        try:
                            while p_start < seq_len_p:
                                if cancel_event is not None and cancel_event.is_set():
                                    prefill_cancelled = True
                                    break
                                while ckpt_cursor < len(ckpt_schedule) and ckpt_schedule[ckpt_cursor][0] <= p_start:
                                    ckpt_cursor += 1
                                next_ckpt_pos = ckpt_schedule[ckpt_cursor][0] if ckpt_cursor < len(ckpt_schedule) else 0
                                next_ckpt_pin = ckpt_schedule[ckpt_cursor][1] if ckpt_cursor < len(ckpt_schedule) else False
                                step_chunk = prefill_chunk
                                if dev.type == "cuda" and step_chunk > 256 and (p_start + step_chunk) > 4096:
                                    try:
                                        _s_free = torch.cuda.mem_get_info(dev)[0]
                                        _s_cache = max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
                                        _s_avail_mb = (_s_free + _s_cache) / (1024.0 ** 2)
                                        while step_chunk > 256:
                                            _attn_est_mb = (num_attn_heads_p * step_chunk * (p_start + step_chunk) * 6.0) / (1024.0 ** 2)
                                            if _attn_est_mb <= 0.40 * _s_avail_mb:
                                                break
                                            step_chunk //= 2
                                    except Exception:
                                        pass
                                p_end = min(seq_len_p, p_start + step_chunk)
                                if next_ckpt_pos > p_start and next_ckpt_pos < p_end:
                                    p_end = next_ckpt_pos
                                prefill_chunk_lens.append(int(p_end - p_start))
                                df_keep_s = p_end
                                if dflash_active and self.dflash_drafter is not None and dflash_hooks is not None:
                                    d_win = self.dflash_drafter.max_sliding_window
                                    if d_win <= 0:
                                        df_keep_s = p_start
                                    else:
                                        df_keep_s = max(p_start, seq_len_p - d_win)
                                        if admit_prefix_cache and next_ckpt_pos >= self.radix_cache.min_tokens and p_end <= next_ckpt_pos:
                                            df_keep_s = min(df_keep_s, max(p_start, next_ckpt_pos - d_win))
                                    if df_keep_s < p_end:
                                        dflash_hooks.arm(rel_start=df_keep_s - p_start)
                                    else:
                                        dflash_hooks.disarm()
                                _q4_mixer_cap[0] = None
                                _t_tr0 = time.perf_counter()
                                if multimodal_bundle is not None:
                                    lm_trunk = getattr(base_trunk, "language_model", base_trunk)
                                    chunk_embeds = multimodal_bundle.inputs_embeds[:, p_start:p_end, :]
                                    chunk_pos = (
                                        multimodal_bundle.position_ids_3d[:, :, p_start:p_end]
                                        if multimodal_bundle.position_ids_3d.ndim == 3
                                        else multimodal_bundle.position_ids_3d[:, p_start:p_end]
                                    )
                                    mm_fwd_kwargs: Dict[str, Any] = {
                                        "input_ids": None,
                                        "inputs_embeds": chunk_embeds,
                                        "position_ids": chunk_pos,
                                        "attention_mask": None if use_unpadded_causal else p_mask[:, :p_end],
                                        "past_key_values": pkv,
                                        "use_cache": True,
                                    }
                                    if getattr(getattr(lm_trunk, "config", None), "ple_layer_ids", None):
                                        mm_fwd_kwargs["ple_input_ids"] = prompt_ids[:, p_start:p_end]
                                    if multimodal_bundle.per_layer_inputs is not None:
                                        mm_fwd_kwargs["per_layer_inputs"] = multimodal_bundle.per_layer_inputs[:, p_start:p_end, :, :]
                                    c_out = lm_trunk(**mm_fwd_kwargs)
                                else:
                                    c_out = base_trunk(
                                        input_ids=prompt_ids[:, p_start:p_end],
                                        attention_mask=None if use_unpadded_causal else p_mask[:, :p_end],
                                        past_key_values=pkv,
                                        use_cache=True,
                                    )
                                pkv = c_out.past_key_values
                                c_h = c_out.last_hidden_state
                                del c_out
                                prefill_trunk_ms += (time.perf_counter() - _t_tr0) * 1000.0

                                if dflash_active and self.dflash_drafter is not None and dflash_hooks is not None and dflash_hooks.enabled:
                                    _t_df0 = time.perf_counter()
                                    aux_chunk = dflash_hooks.pop_concat()
                                    dflash_hooks.disarm()
                                    if aux_chunk is not None:
                                        self.dflash_drafter.commit_target_context(aux_chunk, start_pos=df_keep_s)
                                        del aux_chunk
                                    prefill_dflash_ms += (time.perf_counter() - _t_df0) * 1000.0

                                c_h_mtp = _q4_mixer_cap[0] if (mtp_is_q4 and _q4_mixer_cap[0] is not None) else c_h
                                _q4_mixer_cap[0] = None

                                if mtp_active:
                                    assert self.native_mtp is not None
                                    if mtp_is_q4:
                                        prev_last_1 = (
                                            rolling_mtp_tail[:, -1:, :]
                                            if rolling_mtp_tail is not None
                                            else (c_h_mtp[:, :1, :] if p_start > 0 else None)
                                        )
                                        self.native_mtp.append_streaming_prefill_chunk(
                                            full_input_ids=prompt_ids,
                                            h_prev_last_gpu=prev_last_1,
                                            h_chunk_gpu=c_h_mtp,
                                            p_start=p_start,
                                            p_end=p_end,
                                        )
                                        rolling_mtp_tail = c_h_mtp[:, -1:, :].clone()
                                    else:
                                        prev_last_1 = rolling_tail[:, -1:, :] if rolling_tail is not None else None
                                        self.native_mtp.append_streaming_prefill_chunk(
                                            full_input_ids=prompt_ids,
                                            h_prev_last_gpu=prev_last_1,
                                            h_chunk_gpu=c_h,
                                            p_start=p_start,
                                            p_end=p_end,
                                        )

                                if rolling_tail is None or int(c_h.shape[1]) >= 8:
                                    rolling_tail = c_h[:, -min(8, int(c_h.shape[1])) :, :].clone()
                                else:
                                    cat_t = torch.cat([rolling_tail, c_h], dim=1)
                                    rolling_tail = cat_t[:, -min(8, int(cat_t.shape[1])) :, :].clone()
                                    del cat_t
                                del c_h, c_h_mtp

                                if next_ckpt_pos > 0 and p_end == next_ckpt_pos and pkv is not None and rolling_tail is not None:
                                    b_pkv = _clone_cache_tree_to_device(pkv, cpu_dev)
                                    b_htail = rolling_tail.detach().to(device=cpu_dev, copy=True)
                                    b_df = (
                                        self.dflash_drafter.snapshot_kv_cpu(next_ckpt_pos)
                                        if (dflash_active and self.dflash_drafter is not None)
                                        else None
                                    )
                                    pending_interior_ckpts.append((next_ckpt_pos, next_ckpt_pin, b_pkv, b_htail, b_df))
                                    ckpt_cursor += 1

                                p_start = p_end
                                if (
                                    dev.type == "cuda"
                                    and p_start < seq_len_p
                                    and (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)) > 768 * (1024 ** 2)
                                ):
                                    torch.cuda.empty_cache()
                            break
                        except Exception as oom_exc:
                            if not is_cuda_oom_error(oom_exc) or _prefill_attempt >= 3:
                                raise
                            if dflash_hooks is not None:
                                dflash_hooks.disarm()
                            _q4_mixer_cap[0] = None
                            pkv = None
                            rolling_tail = None
                            rolling_mtp_tail = None
                            pending_interior_ckpts = []
                            old_chunk = prefill_chunk
                            prefill_chunk = max(64, prefill_chunk // 2)
                            self.reclaim_vram_under_pressure(
                                level=_prefill_attempt + 1,
                                reason=f"prefill_oom_seq{seq_len_p}_chunk{old_chunk}->{prefill_chunk}",
                            )
                            if hit_entry is not None:
                                pkv = hit_entry.materialize_pkv(dev)
                                h_prev_tail_gpu = hit_entry.h_tail_cpu.to(device=dev)
                            if mtp_active and self.native_mtp is not None:
                                self.native_mtp.prepare_streaming_prefill(
                                    total_prompt_len=seq_len_p,
                                    start_offset=start_offset,
                                    kv_cpu_snap=hit_mtp_kv_cpu,
                                )
                            if dflash_active and self.dflash_drafter is not None:
                                self.dflash_drafter.prepare_streaming_prefill(
                                    total_prompt_len=seq_len_p,
                                    start_offset=start_offset,
                                    kv_cpu_snap=hit_dflash_kv_cpu,
                                )
                finally:
                    if _q4_mixer_hook is not None:
                        _q4_mixer_hook.remove()

                if prefill_cancelled:
                    del rolling_tail, pkv
                    stats_c = SpeculativeDecodeStats(
                        generated_ids=[], emitted_tokens=0, forward_steps=0,
                        draft_proposed=0, draft_accepted=0, pld_proposed=0, pld_accepted=0,
                        eagle_proposed=0, eagle_accepted=0, elapsed_s=time.perf_counter() - t_start,
                        ms_per_token=0.0, tok_per_s=0.0, tokens_per_step=1.0, acceptance_rate_pct=0.0,
                        total_pcie_mb=0.0, pcie_mb_per_token=0.0, pcie_mb_per_step=0.0, tlb_hit_rate_pct=100.0,
                    )
                    return stats_c, "cancelled"

                assert rolling_tail is not None
                ctx_tail = rolling_tail
                last_logits = lm_head_mod(ctx_tail[:, -1:, :])[0, -1]
                h_verified = (
                    rolling_mtp_tail[:, -1:, :].clone()
                    if (mtp_is_q4 and rolling_mtp_tail is not None)
                    else ctx_tail[:, -1:, :].clone()
                )
            else:
                prefill_chunk_lens = []
                prefill_trunk_ms = 0.0
                prefill_dflash_ms = 0.0
                prefill_radix_save_ms = 0.0
                _attn_impl_p = "unknown"
                hit_entry = None
                start_offset = 0
                h_prev_tail_gpu = None
                hit_mtp_kv_cpu = None
                pending_interior_ckpts = []
                df_keep_s_full = 0
                if dflash_active and self.dflash_drafter is not None and dflash_hooks is not None:
                    seq_len_f = int(prompt_ids.shape[1])
                    self.dflash_drafter.prepare_streaming_prefill(total_prompt_len=seq_len_f, start_offset=0)
                    d_win = self.dflash_drafter.max_sliding_window
                    df_keep_s_full = max(0, seq_len_f - d_win) if d_win > 0 else 0
                    dflash_hooks.arm(rel_start=df_keep_s_full)
                out = self.model(input_ids=prompt_ids, attention_mask=p_mask, use_cache=True)
                pkv = out.past_key_values
                last_logits = out.logits[0, -1]
                assert hook.last_hidden is not None
                h_suffix = hook.last_hidden
                del out
                if dflash_active and self.dflash_drafter is not None and dflash_hooks is not None and dflash_hooks.enabled:
                    aux_full = dflash_hooks.pop_concat()
                    dflash_hooks.disarm()
                    if aux_full is not None:
                        self.dflash_drafter.commit_target_context(aux_full, start_pos=df_keep_s_full)
                        del aux_full
                h_verified = h_suffix[:, -1:, :].clone()
                ctx_tail = h_suffix[:, -min(8, int(h_suffix.shape[1])) :, :].clone()
                if mtp_active:
                    assert self.native_mtp is not None
                    self.native_mtp.prefill_from_hidden(prompt_ids, h_suffix)
                del h_suffix

            first_bm_gpu: Optional[torch.Tensor] = None
            if grammar_tracker is not None and not still_thinking:
                first_bm_gpu = grammar_tracker.current_bitmask_gpu(dev)
                if enable_thinking and thought_open_ids:
                    first_bm_gpu = first_bm_gpu.clone()
                    for to_id in thought_open_ids:
                        if 0 <= int(to_id) < model_vocab_sz and (int(to_id) >> 5) < int(first_bm_gpu.numel()):
                            first_bm_gpu[int(to_id) >> 5] |= int(1 << (int(to_id) & 31))

            if use_fast_greedy_spec and first_bm_gpu is None:
                first_tok = int(last_logits.argmax(dim=-1).item())
            else:
                first_tok = sample_single_token_with_bitmask(
                    last_logits,
                    seen_ids=prompt_list,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    generated_ids=(),
                    gen_rng=gen_rng,
                    bitmask_gpu=first_bm_gpu,
                    vocab_size=model_vocab_sz,
                )
            del last_logits
            c_ema = ctx_tail.mean(dim=1, keepdim=True).clone()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            # Save interior Radix block checkpoints, pinned system+tools boundary, and exact prompt-tip into CPU Radix Trie (`0` VRAM!)
            _t_rx0 = time.perf_counter()
            if (
                admit_prefix_cache
                and base_trunk is not None
                and pkv is not None
                and int(prompt_ids.shape[1]) >= self.radix_cache.min_tokens
            ):
                cpu_dev = torch.device("cpu")
                for c_pos, c_pin, c_pkv_cpu, c_htail_cpu, c_df_cpu in pending_interior_ckpts:
                    if c_pos >= self.radix_cache.min_tokens:
                        c_mtp = (
                            self.native_mtp.snapshot_kv_cpu(c_pos - 1)
                            if (mtp_active and self.native_mtp is not None)
                            else None
                        )
                        self._store_prefix_entry(
                            radix_prompt_list[:c_pos],
                            c_pkv_cpu,
                            c_htail_cpu,
                            c_mtp,
                            pinned_system=c_pin,
                            dflash_kv_cpu=c_df_cpu,
                        )
                full_pkv_cpu = _clone_cache_tree_to_device(pkv, cpu_dev)
                full_h_tail_cpu = ctx_tail.detach().to(device=cpu_dev, copy=True)
                full_mtp_cpu = self.native_mtp.snapshot_kv_cpu() if mtp_active and self.native_mtp is not None else None
                full_dflash_cpu = self.dflash_drafter.snapshot_kv_cpu() if dflash_active and self.dflash_drafter is not None else None
                self._store_prefix_entry(
                    radix_prompt_list,
                    full_pkv_cpu,
                    full_h_tail_cpu,
                    full_mtp_cpu,
                    pinned_system=False,
                    dflash_kv_cpu=full_dflash_cpu,
                )
            prefill_radix_save_ms = (time.perf_counter() - _t_rx0) * 1000.0
            prefill_profile = {
                "attn_impl": _attn_impl_p,
                "chunks": prefill_chunk_lens,
                "trunk_ms": round(prefill_trunk_ms, 1),
                "dflash_ms": round(prefill_dflash_ms, 1),
                "radix_save_ms": round(prefill_radix_save_ms, 1),
            }

            del ctx_tail, h_prev_tail_gpu, pending_interior_ckpts, block_dflash_kv_cpu
            # Release oversized prefill scratch buffer (`~320 MiB` at 4096 chunk) before KV/graph binding
            if dev.type == "cuda":
                from runtime.moe_tlb_kernels import get_shared_moe_workspace

                ws_p = get_shared_moe_workspace(dev)
                if int(ws_p.prefill_out_f32.numel()) > 256 * 10 * 2048:
                    ws_p.prefill_out_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
                if int(ws_p.prefill_wina_stage.numel()) > 0:
                    ws_p.prefill_wina_stage = torch.empty((0,), dtype=torch.uint8, device=dev)
                if int(ws_p.prefill_tc_bf16.numel()) > 0:
                    ws_p.prefill_tc_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=dev)

            if torch.cuda.is_available() and dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ttft_ms = (time.perf_counter() - t_start) * 1000.0
            t_decode_start = time.perf_counter()

            for mlp in self.paged_layers.values():
                mlp.reset_telemetry(clear_tlb=False)

            seq_ids: List[int] = prompt_list + [first_tok]
            radix_seq_ids: List[int] = radix_prompt_list + [first_tok]
            gen_ids: List[int] = []
            last_tok = first_tok

            forward_steps = 0
            draft_proposed = 0
            draft_accepted = 0
            pld_proposed = 0
            pld_accepted = 0
            eagle_proposed = 0
            eagle_accepted = 0
            dflash_proposed = 0
            dflash_accepted = 0
            dflash_tree_steps = 0
            dflash_tree_hits = 0
            use_dflash_adaptive = bool(
                self.dflash_adaptive
                and dflash_active
                and self.dflash_drafter is not None
                and self.dflash_drafter.block_size >= 8
            )
            dflash_ctrl = (
                _AdaptiveDFlashController(max_block_size=self.dflash_drafter.block_size)
                if (use_dflash_adaptive and self.dflash_drafter is not None)
                else None
            )
            prev_demand_misses = 0
            l3_misses_per_tok_ema = 32.0
            try:
                max_k_cap = MAX_FUSED_DECODE_TOKENS - 1
                mtp_warm_k = (
                    max(0, min(max_k_cap, int(mtp_draft_k)))
                    if mtp_draft_k is not None
                    else max(1, min(max_k_cap, int(os.environ.get("TMMU_MTP_WARM_K", "2").strip() or "2")))
                )
            except ValueError:
                mtp_warm_k = 2
            try:
                mtp_mapped_conf = (
                    max(0.0, min(0.99, float(mtp_min_conf)))
                    if mtp_min_conf is not None
                    else max(0.0, min(0.99, float(os.environ.get("TMMU_MTP_MIN_CONF", "0.55").strip() or "0.55")))
                )
            except ValueError:
                mtp_mapped_conf = 0.55
            mtp_warm_miss_thresh = max(12.0, 0.45 * float(len(self.paged_layers)))

            if first_tok in eos_ids:
                finish_reason = "stop"
            else:
                if (
                    not still_thinking
                    and enable_thinking
                    and thought_end_id is not None
                    and eff_think_budget > 0
                    and first_tok in thought_open_ids
                ):
                    still_thinking = True
                elif still_thinking and (first_tok == thought_end_id or first_tok in tool_open_ids):
                    still_thinking = False
                    if dflash_ctrl is not None:
                        dflash_ctrl.on_exit_thinking()
                if grammar_tracker is not None and not still_thinking and first_tok != thought_end_id:
                    grammar_tracker.accept_token(first_tok)
                gen_ids.append(first_tok)
                if on_step_tokens is not None:
                    on_step_tokens([first_tok])

            if stop_list and gen_ids:
                cur_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if any(st in cur_txt for st in stop_list):
                    finish_reason = "stop"

            max_total_len = int(prompt_ids.shape[1]) + max_new_tokens + 16
            runner = (
                None
                if getattr(self.model, "_disable_cuda_graphs", False)
                else getattr(self.model, "_nvm_graph_runner", None)
            )
            runner_bound = False
            if finish_reason != "stop" and runner is not None and runner.is_supported:
                try:
                    runner_bound = runner.bind_prefill_cache(
                        pkv,
                        seq_len=int(prompt_ids.shape[1]),
                        max_total_len=max_total_len,
                        evict_source=True,
                        rope_delta=rope_delta,
                    )
                except Exception as bind_exc:
                    if not is_cuda_oom_error(bind_exc):
                        raise
                    self.reclaim_vram_under_pressure(level=2, reason="bind_kv_oom")
                    runner_bound = False
                if runner_bound:
                    pkv = None
                    if dflash_hooks is not None:
                        # CUDA Graph decode captures `runner.last_aux_hidden_gpu` directly; detach Python prefill hooks!
                        dflash_hooks.close()
                        dflash_hooks = None
                    if (
                        dev.type == "cuda"
                        and (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)) > 512 * (1024 ** 2)
                    ):
                        torch.cuda.empty_cache()
            ones_mask_buf = None if runner_bound else torch.ones((1, max_total_len), dtype=torch.long, device=dev)

            while finish_reason != "stop" and len(gen_ids) < max_new_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    finish_reason = "cancelled"
                    break

                # Enforce separate `thinking_token_budget` (`doug.sh`) or thinking loop guard so reasoning never starves answers!
                if still_thinking and force_close_ids and (len(gen_ids) >= eff_think_budget or loop_force_close_now):
                    still_thinking = False
                    loop_force_close_now = False
                    if dflash_ctrl is not None:
                        dflash_ctrl.on_exit_thinking()
                    if len(gen_ids) + len(force_close_ids) < max_new_tokens:
                        feed_seq = [last_tok, *force_close_ids[:-1]]
                        advanced_ok = True
                        for ft in feed_seq:
                            if runner_bound and runner is not None and runner.can_run_step(1):
                                _, h_ft, _ = runner.step([int(ft)], return_logits=False)
                                runner.finalize_step(1, 1)
                                forward_steps += 1
                                if dflash_active and self.dflash_drafter is not None and runner.last_aux_hidden_gpu is not None:
                                    self.dflash_drafter.commit_target_context(runner.last_aux_hidden_gpu[:, :1, :])
                                elif mtp_active and self.native_mtp is not None:
                                    self.native_mtp.draft_k_tokens(
                                        last_tok_id=int(ft), last_hidden=h_verified, max_draft_tokens=1, min_conf=2.0
                                    )
                                    self.native_mtp.commit_verified_tokens(0)
                                h_verified = h_ft[:, -1:, :].clone()
                            elif not runner_bound and ones_mask_buf is not None:
                                clen = len(seq_ids) - 1
                                s_t = torch.tensor([[int(ft)]], dtype=torch.long, device=dev)
                                if dflash_active and dflash_hooks is not None:
                                    dflash_hooks.arm(0)
                                out_ft = self.model(
                                    input_ids=s_t,
                                    attention_mask=ones_mask_buf[:, : clen + 1],
                                    past_key_values=pkv,
                                    use_cache=True,
                                )
                                pkv = out_ft.past_key_values
                                forward_steps += 1
                                if dflash_active and self.dflash_drafter is not None and dflash_hooks is not None and dflash_hooks.enabled:
                                    aux_ft = dflash_hooks.pop_concat()
                                    dflash_hooks.disarm()
                                    if aux_ft is not None:
                                        self.dflash_drafter.commit_target_context(aux_ft[:, :1, :])
                                        del aux_ft
                                elif mtp_active and self.native_mtp is not None:
                                    self.native_mtp.draft_k_tokens(
                                        last_tok_id=int(ft), last_hidden=h_verified, max_draft_tokens=1, min_conf=2.0
                                    )
                                    self.native_mtp.commit_verified_tokens(0)
                                if hook.last_hidden is not None:
                                    h_verified = hook.last_hidden[:, -1:, :].clone()
                            else:
                                advanced_ok = False
                                break
                        if advanced_ok:
                            gen_ids.extend(force_close_ids)
                            seq_ids.extend(force_close_ids)
                            last_tok = int(force_close_ids[-1])
                            if on_step_tokens is not None:
                                on_step_tokens(list(force_close_ids))
                            continue

                rem = max_new_tokens - len(gen_ids)
                grammar_now = (grammar_tracker is not None) and (not still_thinking)
                k_budget = max(0, rem - 1) if spec_enabled else 0
                if runner_bound:
                    k_budget = min(k_budget, MAX_FUSED_DECODE_TOKENS - 1)

                step0_bm_gpu: Optional[torch.Tensor] = (
                    grammar_tracker.current_bitmask_gpu(dev) if (grammar_now and grammar_tracker is not None) else None
                )
                draft_toks: List[int] = []
                draft_source = "none"
                dflash_k_req = 0
                dflash_rem_clipped = False
                if k_budget > 0:
                    if eff_draft_mode == "pld_only":
                        k_lim = min(gen_helper.pld_long_draft_tokens, k_budget)
                        min_ord = 2 if allow_2gram_pld else 3
                        draft_toks, _ = self.pld_drafter.draft(
                            seq_ids, k_lim, eos_ids=eos_ids, min_order_override=min_ord
                        )
                        if draft_toks:
                            draft_source = "pld"
                    elif eff_draft_mode == "eagle_only":
                        if self.draft_head is not None:
                            k_lim = min(gen_helper.max_draft_tokens, k_budget)
                            draft_toks = self.draft_head.draft(
                                h_verified=h_verified,
                                last_tok_id=last_tok,
                                c_ema=c_ema,
                                embed_fn=embed_fn,
                                max_draft_tokens=k_lim,
                                step0_conf_threshold=eff_s0_conf,
                                later_conf_threshold=eff_lt_conf,
                                step0_margin_threshold=eff_s0_marg,
                                later_margin_threshold=eff_lt_marg,
                                min_cum_prob=eff_min_cum,
                                eos_ids=eos_ids,
                            )
                            if draft_toks:
                                draft_source = "eagle"
                    elif eff_draft_mode in ("dflash", "dflash_only"):
                        if dflash_active and self.dflash_drafter is not None:
                            if dflash_ctrl is not None:
                                dflash_k_req = min(k_budget, dflash_ctrl.current_k)
                                dflash_rem_clipped = k_budget < dflash_ctrl.current_k
                            else:
                                dflash_k_req = min(k_budget, self.dflash_drafter.max_draft_tokens)
                            pld_fusion_on = (
                                eff_draft_mode == "dflash"
                                and os.environ.get("TMMU_DFLASH_PLD_FUSION", "1").strip().lower()
                                not in ("0", "false", "no", "off")
                            )
                            cand_pld: List[int] = []
                            matched_n = 0
                            if pld_fusion_on and dflash_k_req > 0:
                                cand_pld, matched_n = self.pld_drafter.draft(
                                    seq_ids, dflash_k_req, eos_ids=eos_ids, min_order_override=3
                                )
                            if cand_pld and matched_n >= 6 and len(cand_pld) >= dflash_k_req:
                                draft_toks = cand_pld[:dflash_k_req]
                                draft_source = "pld"
                            else:
                                pld_bonus = (
                                    5.5 if matched_n >= 5 else (4.25 if matched_n == 4 else (3.25 if matched_n >= 3 else 0.0))
                                ) if cand_pld else 0.0
                                try:
                                    draft_toks = self.dflash_drafter.draft_block(
                                        anchor_tok_id=last_tok,
                                        max_draft_tokens=dflash_k_req,
                                        step0_bitmask_gpu=step0_bm_gpu,
                                        pld_hint_ids=cand_pld if pld_bonus > 0.0 else None,
                                        pld_logit_bonus=pld_bonus,
                                        enable_survival_gate=self.dflash_drafter.survival_gate_enabled,
                                    )
                                except Exception as df_exc:
                                    if not is_cuda_oom_error(df_exc):
                                        raise
                                    dflash_active = False
                                    draft_toks = []
                                    self.reclaim_vram_under_pressure(
                                        level=1, reason="dflash_draft_oom", preserve_graph_runner=True
                                    )
                                if draft_toks:
                                    draft_source = "dflash"
                    elif eff_draft_mode == "mtp_only":
                        if self.native_mtp is not None:
                            all_mapped_now = bool(
                                self.paged_layers
                                and all(getattr(m.tlb_cache, "all_experts_mapped", False) for m in self.paged_layers.values())
                            )
                            if all_mapped_now:
                                k_mtp = min(mtp_warm_k, k_budget)
                                min_c = mtp_mapped_conf
                            elif mtp_warm_k > 1 and forward_steps >= 2 and l3_misses_per_tok_ema <= mtp_warm_miss_thresh:
                                k_mtp = min(mtp_warm_k, k_budget)
                                min_c = max(0.45, mtp_mapped_conf)
                            else:
                                k_mtp = min(2, mtp_warm_k, k_budget)
                                min_c = max(0.50, mtp_mapped_conf)
                            draft_toks, _ = self.native_mtp.draft_k_tokens(
                                last_tok_id=last_tok,
                                last_hidden=h_verified,
                                max_draft_tokens=k_mtp,
                                min_conf=min_c,
                                eos_ids=eos_ids,
                            )
                            if draft_toks:
                                draft_source = "mtp"
                    elif eff_draft_mode == "two_tier":
                        if dflash_active and self.dflash_drafter is not None:
                            if dflash_ctrl is not None:
                                k_df = min(k_budget, dflash_ctrl.current_k)
                                dflash_rem_clipped = k_budget < dflash_ctrl.current_k
                            else:
                                k_df = min(self.dflash_drafter.max_draft_tokens, k_budget)
                            dflash_k_req = k_df
                            cand_pld, matched_n = self.pld_drafter.draft(
                                seq_ids, k_df, eos_ids=eos_ids, min_order_override=3
                            )
                            if cand_pld and matched_n >= 5 and len(cand_pld) >= k_df:
                                draft_toks = cand_pld[:k_df]
                                draft_source = "pld"
                            else:
                                pld_bonus = (
                                    5.5 if matched_n >= 5 else (4.25 if matched_n == 4 else (3.25 if matched_n >= 3 else 0.0))
                                ) if cand_pld else 0.0
                                try:
                                    draft_toks = self.dflash_drafter.draft_block(
                                        anchor_tok_id=last_tok,
                                        max_draft_tokens=k_df,
                                        step0_bitmask_gpu=step0_bm_gpu,
                                        pld_hint_ids=cand_pld if pld_bonus > 0.0 else None,
                                        pld_logit_bonus=pld_bonus,
                                    )
                                except Exception as df_exc:
                                    if not is_cuda_oom_error(df_exc):
                                        raise
                                    dflash_active = False
                                    draft_toks = []
                                    self.reclaim_vram_under_pressure(
                                        level=1, reason="dflash_draft_oom", preserve_graph_runner=True
                                    )
                                if draft_toks:
                                    draft_source = "dflash"
                        else:
                            is_moe_graph = runner_bound and not allow_2gram_pld
                            pld_min_ord = 4 if is_moe_graph else 3
                            k_pld = min(3 if is_moe_graph else gen_helper.pld_long_draft_tokens, k_budget)
                            cand_pld, matched_n = self.pld_drafter.draft(
                                seq_ids, k_pld, eos_ids=eos_ids, min_order_override=pld_min_ord
                            )
                            if cand_pld and matched_n >= pld_min_ord:
                                draft_toks = cand_pld
                                draft_source = "pld"
                            elif self.native_mtp is not None:
                                all_mapped_now = bool(
                                    self.paged_layers
                                    and all(getattr(m.tlb_cache, "all_experts_mapped", False) for m in self.paged_layers.values())
                                )
                                if all_mapped_now:
                                    k_mtp = min(mtp_warm_k, k_budget)
                                    min_c = mtp_mapped_conf
                                elif mtp_warm_k > 1 and forward_steps >= 2 and l3_misses_per_tok_ema <= mtp_warm_miss_thresh:
                                    k_mtp = min(mtp_warm_k, k_budget)
                                    min_c = max(0.45, mtp_mapped_conf)
                                else:
                                    k_mtp = min(2, mtp_warm_k, k_budget)
                                    min_c = max(0.50, mtp_mapped_conf)
                                cand_mtp, _ = self.native_mtp.draft_k_tokens(
                                    last_tok_id=last_tok,
                                    last_hidden=h_verified,
                                    max_draft_tokens=k_mtp,
                                    min_conf=min_c,
                                    eos_ids=eos_ids,
                                )
                                if cand_mtp:
                                    draft_toks = cand_mtp
                                    draft_source = "mtp"
                            elif not is_moe_graph:
                                if self.draft_head is not None:
                                    k_eag = min(gen_helper.max_draft_tokens, k_budget)
                                    draft_toks = self.draft_head.draft(
                                        h_verified=h_verified,
                                        last_tok_id=last_tok,
                                        c_ema=c_ema,
                                        embed_fn=embed_fn,
                                        max_draft_tokens=k_eag,
                                        step0_conf_threshold=eff_s0_conf,
                                        later_conf_threshold=eff_lt_conf,
                                        step0_margin_threshold=eff_s0_marg,
                                        later_margin_threshold=eff_lt_marg,
                                        min_cum_prob=eff_min_cum,
                                        eos_ids=eos_ids,
                                    )
                                    if draft_toks:
                                        draft_source = "eagle"
                                if not draft_toks and allow_2gram_pld:
                                    cand_bi, _ = self.pld_drafter.draft(
                                        seq_ids, min(2, k_budget), eos_ids=eos_ids, min_order_override=2
                                    )
                                    if cand_bi:
                                        draft_toks = cand_bi
                                        draft_source = "pld"

                step_bitmasks_gpu: Optional[torch.Tensor] = None
                if grammar_now and grammar_tracker is not None:
                    draft_toks, step_bitmasks_gpu, _ = grammar_tracker.filter_draft_and_build_step_bitmasks(
                        draft_toks, dev
                    )
                    if not draft_toks:
                        draft_source = "none"

                K = len(draft_toks)
                M = K + 1
                if runner_bound and runner is not None and not runner.can_run_step(M):
                    # Try falling back from speculative `M>1` to `M=1` first; if even `M=1` hits VRAM ceiling, stop cleanly!
                    if K > 0 and runner.can_run_step(1):
                        draft_toks = []
                        draft_source = "none"
                        K = 0
                        M = 1
                        if step_bitmasks_gpu is not None:
                            step_bitmasks_gpu = step_bitmasks_gpu[:1]
                    else:
                        finish_reason = "length"
                        break

                draft_proposed += K
                if draft_source == "pld":
                    pld_proposed += K
                elif draft_source == "eagle":
                    eagle_proposed += K
                elif draft_source == "dflash":
                    dflash_proposed += K

                step_fast_greedy = use_fast_greedy_spec and (step_bitmasks_gpu is None)
                use_graph_step = runner_bound and runner is not None and runner.can_run_step(M)
                tree_alts: List[int] = []
                tree_main_len = 0
                _runner_arch = getattr(runner, "arch_kind", "") if runner is not None else ""
                _tree_arch_ok = _runner_arch in ("gemma4", "qwen3_next", "qwen4_exp")
                if (
                    use_graph_step
                    and step_fast_greedy
                    and draft_source == "dflash"
                    and runner is not None
                    and _tree_arch_ok
                    and self.dflash_drafter is not None
                    and K >= 4
                ):
                    try:
                        req_alts = int(os.environ.get("TMMU_DFLASH_TREE_ALTS", "0").strip() or "0")
                    except ValueError:
                        req_alts = 0
                    if req_alts > 0:
                        raw_alts = getattr(self.dflash_drafter, "_last_pos0_alts", None) or []
                        cand_alts = [int(t) for t in raw_alts if int(t) != int(draft_toks[0]) and int(t) >= 0][:req_alts]
                        if cand_alts:
                            max_m_tree = min(16, int(getattr(runner, "max_m", 16) or 16))
                            # Opportunistic zero-shrink root-branch tree verification: pack root alternatives
                            # into the ALREADY-FREE slots of the m16 tile (`free_slots = max_m_tree - 1 - K`)
                            # without ever shrinking high-acceptance main chains (`K = 15`)!
                            free_slots = max_m_tree - 1 - K
                            if free_slots > 0:
                                eff_alts = cand_alts[:free_slots]
                                if eff_alts and runner.can_run_step(1 + K + len(eff_alts)):
                                    tree_alts = eff_alts
                                    tree_main_len = 1 + K
                                    M = tree_main_len + len(tree_alts)
                                    dflash_tree_steps += 1
                step_logits_gpu: Optional[torch.Tensor] = None
                eager_aux_step: Optional[torch.Tensor] = None
                if use_graph_step:
                    try:
                        pred_ids_graph, h_step_all, step_logits_gpu = runner.step(
                            [last_tok, *draft_toks, *tree_alts],
                            return_logits=not step_fast_greedy,
                            tree_main_len=tree_main_len,
                        )
                    except Exception as step_exc:
                        if not is_cuda_oom_error(step_exc):
                            raise
                        self.reclaim_vram_under_pressure(
                            level=2,
                            reason=f"decode_graph_step_oom_M{M}",
                            preserve_graph_runner=True,
                        )
                        draft_toks = []
                        draft_source = "none"
                        K = 0
                        M = 1
                        if step_bitmasks_gpu is not None:
                            step_bitmasks_gpu = step_bitmasks_gpu[:1]
                        pred_ids_graph, h_step_all, step_logits_gpu = runner.step(
                            [last_tok], return_logits=not step_fast_greedy
                        )
                    forward_steps += 1
                else:
                    assert ones_mask_buf is not None
                    cache_len = len(seq_ids) - 1
                    for _eager_attempt in range(2):
                        step_ids = torch.tensor([[last_tok, *draft_toks]], dtype=torch.long, device=dev)
                        cur_mask = ones_mask_buf[:, : cache_len + M]

                        if K > 0:
                            from runtime.qwen3_next_kernels import prepare_hybrid_cache_for_speculative_step

                            prepare_hybrid_cache_for_speculative_step(pkv, K)

                        if dflash_active and dflash_hooks is not None:
                            dflash_hooks.arm(0)
                        eager_fwd_kwargs: Dict[str, Any] = {
                            "input_ids": step_ids,
                            "attention_mask": cur_mask,
                            "past_key_values": pkv,
                            "use_cache": True,
                        }
                        if rope_delta != 0:
                            pos_1d = torch.arange(
                                cache_len + rope_delta,
                                cache_len + rope_delta + M,
                                dtype=torch.long,
                                device=dev,
                            ).unsqueeze(0)
                            if multimodal_bundle is not None and multimodal_bundle.position_ids_3d.ndim == 3:
                                eager_fwd_kwargs["position_ids"] = pos_1d.unsqueeze(0).expand(3, -1, -1)
                            else:
                                eager_fwd_kwargs["position_ids"] = pos_1d
                        try:
                            out = self.model(**eager_fwd_kwargs)
                            break
                        except Exception as eager_exc:
                            if not is_cuda_oom_error(eager_exc) or _eager_attempt >= 1:
                                raise
                            if dflash_hooks is not None:
                                dflash_hooks.disarm()
                            self.reclaim_vram_under_pressure(
                                level=2,
                                reason=f"eager_decode_oom_M{M}",
                            )
                            draft_toks = []
                            draft_source = "none"
                            K = 0
                            M = 1
                            if step_bitmasks_gpu is not None:
                                step_bitmasks_gpu = step_bitmasks_gpu[:1]
                    pkv = out.past_key_values
                    forward_steps += 1
                    if dflash_active and dflash_hooks is not None and dflash_hooks.enabled:
                        eager_aux_step = dflash_hooks.pop_concat()
                        dflash_hooks.disarm()
                    assert hook.last_hidden is not None
                    h_step_all = hook.last_hidden
                    step_logits_gpu = out.logits
                    pred_ids_graph = []

                emitted_visible: List[int] = []
                n_acc = 0
                hit_eos = False

                if step_fast_greedy:
                    pred_ids = pred_ids_graph if use_graph_step else step_logits_gpu[0].argmax(dim=-1).tolist()  # type: ignore[index]
                    valid_kv_added = 0
                    for j in range(K):
                        if pred_ids[j] == draft_toks[j]:
                            n_acc += 1
                            tid = int(draft_toks[j])
                            valid_kv_added += 1
                            if tid in eos_ids:
                                hit_eos = True
                                finish_reason = "stop"
                                break
                            emitted_visible.append(tid)
                        else:
                            break

                    if not hit_eos and (len(gen_ids) + len(emitted_visible) < max_new_tokens):
                        bonus_tok = int(pred_ids[n_acc])
                        valid_kv_added += 1
                        if bonus_tok in eos_ids:
                            hit_eos = True
                            finish_reason = "stop"
                        else:
                            emitted_visible.append(bonus_tok)
                            # Root-Branch Tree Hit: if position-1 main draft rejected, check if `bonus_tok` was already verified in `tree_alts`!
                            if (
                                n_acc == 0
                                and tree_alts
                                and tree_main_len > 0
                                and use_graph_step
                                and runner is not None
                                and bonus_tok in tree_alts
                                and (len(gen_ids) + len(emitted_visible) < max_new_tokens)
                            ):
                                alt_i = tree_alts.index(bonus_tok)
                                alt_slot = tree_main_len + alt_i
                                cur_kv_pos = int(runner.cur_seq_len)
                                runner.copy_kv_slot(cur_kv_pos + alt_slot, cur_kv_pos + 1)
                                runner.copy_gdn_slot(alt_slot, 1)
                                runner.copy_aux_slot(alt_slot, 1)
                                bonus2 = int(pred_ids[alt_slot])
                                dflash_tree_hits += 1
                                n_acc += 1
                                valid_kv_added += 1
                                if bonus2 in eos_ids:
                                    hit_eos = True
                                    finish_reason = "stop"
                                else:
                                    emitted_visible.append(bonus2)
                else:
                    assert step_logits_gpu is not None
                    n_acc, emitted_visible, valid_kv_added, hit_eos = verify_stochastic_speculative_step(
                        step_logits=step_logits_gpu,
                        draft_toks=draft_toks,
                        seq_ids=seq_ids,
                        eos_ids=eos_ids,
                        max_remaining_tokens=max_new_tokens - len(gen_ids),
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        generated_ids=gen_ids,
                        gen_rng=gen_rng,
                        bitmasks_gpu=step_bitmasks_gpu,
                        vocab_size=model_vocab_sz,
                    )
                    if hit_eos:
                        finish_reason = "stop"

                # If a JSON grammar is waiting for `</think>` to close, truncate any speculative tokens past `</think>`
                # so the very first answer token is verified under the active grammar bitmask on the next step!
                if still_thinking and grammar_tracker is not None and thought_end_id in emitted_visible:
                    te_idx = emitted_visible.index(thought_end_id)
                    if te_idx + 1 < len(emitted_visible):
                        emitted_visible = emitted_visible[: te_idx + 1]
                        valid_kv_added = te_idx + 1
                        n_acc = min(n_acc, te_idx + 1)
                        hit_eos = False
                        if finish_reason == "stop":
                            finish_reason = "length"

                draft_accepted += n_acc
                if draft_source == "pld":
                    pld_accepted += n_acc
                elif draft_source == "eagle":
                    eagle_accepted += n_acc
                elif draft_source == "dflash":
                    dflash_accepted += n_acc
                if draft_source in ("dflash", "pld") and dflash_ctrl is not None and dflash_k_req > 0:
                    dflash_ctrl.record_step(
                        k_requested=dflash_k_req,
                        k_verified=K,
                        n_accepted=n_acc,
                        rem_clipped=dflash_rem_clipped,
                        allow_b6=bool(still_thinking or temperature <= 1e-5),
                    )

                eff_kv_add = max(1, valid_kv_added)
                if use_graph_step:
                    assert runner is not None
                    runner.finalize_step(M, eff_kv_add)
                    if dflash_active and self.dflash_drafter is not None and runner.last_aux_hidden_gpu is not None:
                        self.dflash_drafter.commit_target_context(runner.last_aux_hidden_gpu[:, :eff_kv_add, :])
                    if mtp_active and self.native_mtp is not None:
                        self.native_mtp.commit_verified_tokens(n_acc)
                    if K > 0:
                        for mlp in self.paged_layers.values():
                            if hasattr(mlp, "commit_speculative_step"):
                                mlp.commit_speculative_step(n_acc)
                elif K > 0:
                    from runtime.qwen3_next_kernels import finalize_or_rollback_hybrid_cache

                    finalize_or_rollback_hybrid_cache(pkv, M, eff_kv_add)
                    if dflash_active and self.dflash_drafter is not None and eager_aux_step is not None:
                        self.dflash_drafter.commit_target_context(eager_aux_step[:, :eff_kv_add, :])
                    if mtp_active and self.native_mtp is not None:
                        self.native_mtp.commit_verified_tokens(n_acc)
                    for mlp in self.paged_layers.values():
                        if hasattr(mlp, "commit_speculative_step"):
                            mlp.commit_speculative_step(n_acc)
                else:
                    if dflash_active and self.dflash_drafter is not None and eager_aux_step is not None:
                        self.dflash_drafter.commit_target_context(eager_aux_step[:, :1, :])
                    if mtp_active and self.native_mtp is not None:
                        self.native_mtp.commit_verified_tokens(0)
                del eager_aux_step

                last_valid_pos = max(0, valid_kv_added - 1)
                h_slice_v = h_step_all[:, last_valid_pos : last_valid_pos + 1, :]
                h_verified = (
                    h_slice_v.clone()
                    if (self.draft_head is not None or self.native_mtp is not None)
                    else h_slice_v
                )
                if self.draft_head is not None and c_ema.shape[-1] == h_step_all.shape[-1]:
                    for pos_i in range(max(1, valid_kv_added)):
                        c_ema.mul_(0.75).add_(h_step_all[:, pos_i : pos_i + 1, :], alpha=0.25)
                cur_demand_misses = sum(int(getattr(m.tlb_cache, "_demand_misses", 0)) for m in self.paged_layers.values())
                step_l3_misses = max(0, cur_demand_misses - prev_demand_misses)
                prev_demand_misses = cur_demand_misses
                l3_misses_per_tok_ema = 0.70 * l3_misses_per_tok_ema + 0.30 * (float(step_l3_misses) / float(max(1, M)))

                if grammar_now and grammar_tracker is not None:
                    for em_tid in emitted_visible:
                        grammar_tracker.accept_token(em_tid)

                if emitted_visible:
                    if still_thinking and (
                        thought_end_id in emitted_visible
                        or any(t in tool_open_ids for t in emitted_visible)
                    ):
                        still_thinking = False
                        if dflash_ctrl is not None:
                            dflash_ctrl.on_exit_thinking()
                    gen_ids.extend(emitted_visible)
                    seq_ids.extend(emitted_visible)
                    radix_seq_ids.extend(emitted_visible)
                    last_tok = emitted_visible[-1]
                    if on_step_tokens is not None:
                        on_step_tokens(emitted_visible)

                    if stop_list:
                        cur_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        if any(st in cur_txt for st in stop_list):
                            finish_reason = "stop"
                            break

                    if loop_guard_enabled and len(gen_ids) >= 48:
                        loop_p = detect_repetition_loop(gen_ids)
                        if loop_p is not None:
                            if still_thinking and force_close_ids and not loop_forced_close:
                                loop_forced_close = True
                                loop_force_close_now = True
                            else:
                                finish_reason = "stop"
                                break

                if hit_eos:
                    break

            if torch.cuda.is_available() and dev.type == "cuda":
                torch.cuda.synchronize(dev)
            decode_elapsed_s = time.perf_counter() - t_decode_start
            elapsed_s = time.perf_counter() - t_start

            # Snapshot completed assistant turn (`prompt_ids + generated_ids`) into the CPU Radix Trie (`0` added TTFT/decode latency!)
            if (
                admit_prefix_cache
                and finish_reason != "cancelled"
                and base_trunk is not None
                and len(gen_ids) >= 4
            ):
                cpu_dev_end = torch.device("cpu")
                if runner_bound and runner is not None and runner.can_export_cache_to_cpu():
                    turn_len = int(runner.cur_seq_len)
                    if turn_len >= self.radix_cache.min_tokens and turn_len <= len(seq_ids):
                        turn_pkv_cpu = runner.export_cache_to_cpu()
                        if turn_pkv_cpu is not None:
                            turn_h_tail_cpu = h_verified.detach().to(device=cpu_dev_end, copy=True)
                            turn_mtp_cpu = (
                                self.native_mtp.snapshot_kv_cpu(turn_len - 1)
                                if (mtp_active and self.native_mtp is not None)
                                else None
                            )
                            turn_df_cpu = (
                                self.dflash_drafter.snapshot_kv_cpu(turn_len)
                                if (dflash_active and self.dflash_drafter is not None)
                                else None
                            )
                            self._store_prefix_entry(
                                radix_seq_ids[:turn_len],
                                turn_pkv_cpu,
                                turn_h_tail_cpu,
                                turn_mtp_cpu,
                                pinned_system=False,
                                dflash_kv_cpu=turn_df_cpu,
                            )
                elif pkv is not None:
                    turn_len_e = len(seq_ids) - (0 if finish_reason == "stop" and hit_eos else 1)
                    if turn_len_e >= self.radix_cache.min_tokens and turn_len_e <= len(seq_ids):
                        turn_pkv_e = _clone_cache_tree_to_device(pkv, cpu_dev_end)
                        turn_ht_e = h_verified.detach().to(device=cpu_dev_end, copy=True)
                        turn_mtp_e = (
                            self.native_mtp.snapshot_kv_cpu(turn_len_e - 1)
                            if (mtp_active and self.native_mtp is not None)
                            else None
                        )
                        turn_df_e = (
                            self.dflash_drafter.snapshot_kv_cpu(turn_len_e)
                            if (dflash_active and self.dflash_drafter is not None)
                            else None
                        )
                        self._store_prefix_entry(
                            radix_seq_ids[:turn_len_e],
                            turn_pkv_e,
                            turn_ht_e,
                            turn_mtp_e,
                            pinned_system=False,
                            dflash_kv_cpu=turn_df_e,
                        )
            del pkv
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available() and dev.type == "cuda":
                from runtime.moe_tlb_kernels import get_shared_moe_workspace

                ws_oom = get_shared_moe_workspace(dev)
                ws_oom.prefill_out_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
                ws_oom.prefill_wina_stage = torch.empty((0,), dtype=torch.uint8, device=dev)
                torch.cuda.empty_cache()
            raise
        finally:
            if dflash_hooks is not None:
                dflash_hooks.close()
            if freeze_l1_promotion:
                for mlp in self.paged_layers.values():
                    if hasattr(mlp.tlb_cache, "set_freeze_l1_promotion"):
                        mlp.tlb_cache.set_freeze_l1_promotion(False)
            hook.close()
            # Release large transient caching-allocator blocks (e.g. after long prefills) so WDDM/WSL2
            # does not stay pinned in Shared GPU Memory over PCIe.
            if torch.cuda.is_available() and dev.type == "cuda":
                try:
                    cached_slack = int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev))
                    slack_thresh = (256 if os.path.exists("/dev/dxg") else 512) * (1024 ** 2)
                    if cached_slack >= slack_thresh:
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        tot_pcie_bytes = 0.0
        tot_hits = 0.0
        tot_misses = 0.0
        tot_demand_misses = 0.0
        tot_la_pref = 0.0
        tot_la_hits = 0.0
        tot_la_wasted = 0.0
        for mlp in self.paged_layers.values():
            t = mlp.tlb_cache.telemetry()
            tot_pcie_bytes += t["pcie_bytes"]
            tot_hits += t["page_hits"]
            tot_misses += t["page_misses"]
            tot_demand_misses += t.get("demand_misses", t["page_misses"])
            tot_la_pref += t.get("lookahead_prefetched", 0.0)
            tot_la_hits += t.get("lookahead_hits", 0.0)
            tot_la_wasted += t.get("lookahead_wasted", 0.0)

        decode_emitted = max(1, len(gen_ids) - 1) if forward_steps > 0 else max(1, len(gen_ids))
        eff_decode_s = decode_elapsed_s if forward_steps > 0 else elapsed_s
        f_steps = max(1, forward_steps)
        tot_pcie_mb = tot_pcie_bytes / float(1024 ** 2)
        tot_req = max(1.0, tot_hits + tot_misses)
        hit_rate = 100.0 * tot_hits / tot_req
        eff_hit_rate = 100.0 * (tot_hits + tot_la_hits) / tot_req
        la_prec = 100.0 * tot_la_hits / max(1.0, tot_la_pref) if tot_la_pref > 0 else 0.0
        la_cov = 100.0 * tot_la_hits / max(1.0, tot_misses) if tot_misses > 0 else 0.0
        acc_rate = 100.0 * float(draft_accepted) / float(max(1, draft_proposed)) if draft_proposed > 0 else 0.0

        stats = SpeculativeDecodeStats(
            generated_ids=gen_ids,
            emitted_tokens=len(gen_ids),
            forward_steps=forward_steps,
            draft_proposed=draft_proposed,
            draft_accepted=draft_accepted,
            pld_proposed=pld_proposed,
            pld_accepted=pld_accepted,
            eagle_proposed=eagle_proposed,
            eagle_accepted=eagle_accepted,
            elapsed_s=elapsed_s,
            ms_per_token=(eff_decode_s * 1000.0) / float(decode_emitted),
            tok_per_s=float(decode_emitted) / max(1e-6, eff_decode_s),
            tokens_per_step=float(decode_emitted) / float(f_steps) if forward_steps > 0 else 1.0,
            acceptance_rate_pct=acc_rate,
            total_pcie_mb=tot_pcie_mb,
            pcie_mb_per_token=tot_pcie_mb / float(decode_emitted),
            pcie_mb_per_step=tot_pcie_mb / float(f_steps),
            tlb_hit_rate_pct=hit_rate,
            demand_misses=int(tot_demand_misses),
            lookahead_prefetched=int(tot_la_pref),
            lookahead_hits=int(tot_la_hits),
            lookahead_wasted=int(tot_la_wasted),
            lookahead_precision_pct=la_prec,
            lookahead_coverage_pct=la_cov,
            effective_stall_free_hit_pct=eff_hit_rate,
            dflash_proposed=dflash_proposed,
            dflash_accepted=dflash_accepted,
        )

        self.requests_served += 1
        self.total_emitted_tokens += len(gen_ids)
        self.last_request_telemetry = self._format_telemetry(
            stats,
            ttft_ms=ttft_ms,
            prefix_reused_tokens=prefix_reused_tokens,
            dflash_adaptive=use_dflash_adaptive,
            dflash_block_hist=(dict(sorted(dflash_ctrl.step_hist.items())) if dflash_ctrl is not None else None),
            prefill_profile=prefill_profile,
            dflash_tree_steps=dflash_tree_steps,
            dflash_tree_hits=dflash_tree_hits,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return stats, finish_reason

    def _format_telemetry(
        self,
        stats: SpeculativeDecodeStats,
        ttft_ms: Optional[float] = None,
        prefix_reused_tokens: int = 0,
        dflash_adaptive: Optional[bool] = None,
        dflash_block_hist: Optional[Dict[int, int]] = None,
        prefill_profile: Optional[Dict[str, Any]] = None,
        dflash_tree_steps: int = 0,
        dflash_tree_hits: int = 0,
    ) -> Dict[str, Any]:
        alloc_mb = float(torch.cuda.memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        out_tel: Dict[str, Any] = {
            "tok_per_s": round(stats.tok_per_s, 2),
            "ms_per_token": round(stats.ms_per_token, 2),
            "elapsed_s": round(stats.elapsed_s, 3),
            "emitted_tokens": stats.emitted_tokens,
            "forward_steps": stats.forward_steps,
            "tokens_per_step": round(stats.tokens_per_step, 2),
            "acceptance_rate_pct": round(stats.acceptance_rate_pct, 1),
            "tlb_hit_rate_pct": round(stats.tlb_hit_rate_pct, 2),
            "effective_stall_free_hit_pct": round(stats.effective_stall_free_hit_pct, 2),
            "pcie_mb_per_token": round(stats.pcie_mb_per_token, 2),
            "cuda_allocated_mb": round(alloc_mb, 1),
            "tlb_slots": self.tlb_slots,
            "initial_tlb_slots": self.initial_tlb_slots,
            "vram_pressure_reclaims": self.vram_pressure_reclaims,
            "last_vram_reclaim": self.last_vram_reclaim,
            "vm_mode": self.vm_mode,
            "draft_mode": self.draft_mode,
            "gdn_in_proj_dtype": get_gdn_in_proj_dtype(),
            "has_dflash2": self.dflash_drafter is not None,
            "dflash_adaptive": self.dflash_adaptive if dflash_adaptive is None else bool(dflash_adaptive),
            "dflash_proposed": int(stats.dflash_proposed),
            "dflash_accepted": int(stats.dflash_accepted),
            "prefix_reused_tokens": int(prefix_reused_tokens),
        }
        if dflash_block_hist:
            out_tel["dflash_block_hist"] = {str(k): int(v) for k, v in dflash_block_hist.items()}
            tot_s = sum(dflash_block_hist.values())
            if tot_s > 0:
                out_tel["dflash_avg_block_size"] = round(
                    sum(float(k) * float(v) for k, v in dflash_block_hist.items()) / float(tot_s), 2
                )
        if ttft_ms is not None:
            out_tel["ttft_ms"] = round(ttft_ms, 1)
        if prefill_profile:
            out_tel["prefill_profile"] = prefill_profile
        if dflash_tree_steps > 0:
            out_tel["dflash_tree_steps"] = int(dflash_tree_steps)
            out_tel["dflash_tree_hits"] = int(dflash_tree_hits)
        return out_tel


# Backward-compatible alias
NeuralVMOpenAIEngine = TensorMMUEngine


_PLAYGROUND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>TensorMMU Playground</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 980px; margin: 24px auto; padding: 0 16px; }
  .hdr { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  h2 { margin: 0; font-size: 1.25rem; }
  a { color: #58a6ff; text-decoration: none; font-size: 0.9rem; }
  a:hover { text-decoration: underline; }
  .bar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px 14px; font-size: 0.85rem; margin-bottom: 12px; }
  .pill { color: #58a6ff; font-weight: 600; }
  .notready { color: #f0883e; font-weight: 600; }
  .warn { color: #d29922; font-size: 0.82rem; margin-top: 6px; font-style: italic; }
  #chat { background: #161b22; border: 1px solid #30363d; border-radius: 8px; height: 480px; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .msg { padding: 10px 14px; border-radius: 8px; white-space: pre-wrap; line-height: 1.45; }
  .user { background: #1f6feb; align-self: flex-end; max-width: 80%; }
  .assistant { background: #21262d; border: 1px solid #30363d; align-self: flex-start; max-width: 88%; }
  .row { display: flex; gap: 8px; margin-top: 12px; }
  .ctrl { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; font-size: 0.85rem; margin-top: 8px; color: #8b949e; }
  .ctrl input { width: 88px; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 4px 8px; }
  textarea { flex: 1; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 10px; font-family: inherit; resize: vertical; min-height: 52px; }
  button { background: #238636; color: #fff; border: none; border-radius: 8px; padding: 0 18px; font-weight: 600; cursor: pointer; }
  button.sec { background: #30363d; padding: 6px 12px; font-weight: 500; }
  button.stop { background: #da3633; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
</style>
</head>
<body>
  <div class="hdr">
    <h2>TensorMMU Agent Server (<code>/v1/chat/completions</code> &amp; <code>/v1/messages</code>)</h2>
    <a href="/about">How TensorMMU Works &rarr;</a>
  </div>
  <div class="bar" id="status">Loading TensorMMU status...</div>
  <div id="chat"></div>
  <div class="row">
    <textarea id="inp" placeholder="Ask anything... (Shift+Enter for newline, Enter to send)"></textarea>
    <button id="send">Send</button>
    <button id="stopBtn" class="stop" style="display:none;">Stop</button>
  </div>
  <div class="ctrl">
    <label>Max tokens: <input id="maxTok" type="number" value="32768" min="16" max="65536" step="1024" /></label>
    <label>Thinking budget: <input id="thinkBud" type="number" value="6144" min="512" max="32768" step="512" /></label>
    <label>Temperature: <input id="temp" type="number" value="0.0" min="0.0" max="2.0" step="0.1" /></label>
    <button id="clearBtn" class="sec">Clear Chat</button>
  </div>
<script>
const msgs = [];
let abortCtrl = null;
async function refreshStatus() {
  const r = await fetch('/v1/tmmu/status');
  const d = await r.json();
  if (!d.ready) {
    const pct = d.lifecycle_progress_pct != null ? ` (${d.lifecycle_progress_pct.toFixed(1)}%)` : '';
    document.getElementById('status').innerHTML =
      `State: <span class="notready">${d.status.toUpperCase()}${pct}</span> &mdash; ${d.lifecycle_detail || 'Preparing model...'}`;
    setTimeout(refreshStatus, 2500);
    return;
  }
  const tel = d.last_request_telemetry;
  const perf = tel ? ` | Last: <span class="pill">${tel.tok_per_s} tok/s</span> (${tel.emitted_tokens} tok, TTFT ${tel.ttft_ms ?? 0} ms, TLB ${tel.tlb_hit_rate_pct}%, PCIe ${tel.pcie_mb_per_token} MB/tok)` : '';
  document.getElementById('status').innerHTML =
    `Model: <span class="pill">${d.active_model}</span> | VRAM: <span class="pill">${d.cuda_allocated_mb} MB</span> | ` +
    `L1: <span class="pill">${d.tlb_slots}</span> + L2: <span class="pill">${d.l2_slots}</span>/${d.max_pages_per_layer} (${d.cuda_graph_mode})` + perf;
}
function addBubble(role, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = text;
  const c = document.getElementById('chat');
  c.appendChild(el);
  c.scrollTop = c.scrollHeight;
  return el;
}
async function sendMsg() {
  const inp = document.getElementById('inp');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const maxTokens = parseInt(document.getElementById('maxTok').value || '32768', 10);
  const thinkBudget = parseInt(document.getElementById('thinkBud').value || '6144', 10);
  const temperature = parseFloat(document.getElementById('temp').value || '0.0');
  document.getElementById('send').disabled = true;
  document.getElementById('stopBtn').style.display = 'inline-block';
  msgs.push({role: 'user', content: text});
  addBubble('user', text);
  const botEl = addBubble('assistant', 'Prefilling prompt...');
  let acc = '';
  let finishReason = null;
  abortCtrl = new AbortController();
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: 'default',
        messages: msgs,
        stream: true,
        temperature,
        max_tokens: maxTokens,
        thinking_token_budget: thinkBudget,
        stream_options: {include_usage: true}
      })
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      botEl.textContent = `[HTTP ${res.status}] ` + (errJson.error?.message || JSON.stringify(errJson));
      msgs.pop();
    } else {
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        const lines = buf.split('\\n');
        buf = lines.pop();
        for (const ln of lines) {
          if (!ln.startsWith('data: ')) continue;
          const payload = ln.slice(6).trim();
          if (payload === '[DONE]') break;
          const j = JSON.parse(payload);
          const ch = j.choices?.[0];
          const delta = ch?.delta?.content || ch?.delta?.reasoning_content || '';
          if (ch?.finish_reason) finishReason = ch.finish_reason;
          if (delta) {
            acc += delta;
            botEl.textContent = acc;
            document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
          }
        }
      }
      if (finishReason === 'length') {
        const note = document.createElement('div');
        note.className = 'warn';
        note.textContent = `[Stopped at max_tokens=${maxTokens} limit]`;
        botEl.appendChild(note);
      }
      msgs.push({role: 'assistant', content: acc});
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      if (acc) msgs.push({role: 'assistant', content: acc});
      else botEl.textContent = '[Generation cancelled]';
    } else {
      botEl.textContent = (acc ? acc + '\\n\\n' : '') + '[Error: ' + e + ']';
    }
  }
  abortCtrl = null;
  document.getElementById('send').disabled = false;
  document.getElementById('stopBtn').style.display = 'none';
  refreshStatus();
}
document.getElementById('send').onclick = sendMsg;
document.getElementById('stopBtn').onclick = () => { if (abortCtrl) abortCtrl.abort(); };
document.getElementById('clearBtn').onclick = () => { msgs.length = 0; document.getElementById('chat').innerHTML = ''; };
document.getElementById('inp').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});
refreshStatus();
</script>
</body>
</html>
"""


def _trim_at_stop_strings(text: str, stop_strings: Optional[Sequence[str]]) -> Tuple[str, Optional[str]]:
    """Returns `(trimmed_text, matched_stop_sequence_or_None)`."""
    if not stop_strings:
        return text, None
    best_idx: Optional[int] = None
    matched: Optional[str] = None
    for s in stop_strings:
        if s:
            pos = text.find(s)
            if pos != -1 and (best_idx is None or pos < best_idx):
                best_idx = pos
                matched = s
    if best_idx is not None:
        return text[:best_idx], matched
    return text, None


def _resolve_thinking_options(body: Dict[str, Any], default_budget: int) -> Tuple[bool, int]:
    """Parses OpenAI (`enable_thinking`, `reasoning_effort`, `thinking_token_budget`) & Anthropic (`thinking`)."""
    ct_kwargs = body.get("chat_template_kwargs") or {}
    anth_think = body.get("thinking")
    enable = bool(body.get("enable_thinking", ct_kwargs.get("enable_thinking", False)))
    budget = int(body.get("thinking_token_budget") or ct_kwargs.get("thinking_token_budget") or default_budget)

    effort = str(body.get("reasoning_effort", "") or "").strip().lower()
    if effort in _EFFORT_TO_BUDGET:
        if effort != "none":
            enable = True
        budget = _EFFORT_TO_BUDGET[effort]
    elif effort == "none":
        enable = False

    if isinstance(anth_think, dict):
        t_mode = str(anth_think.get("type", "disabled")).lower()
        if t_mode == "enabled":
            enable = True
            if anth_think.get("budget_tokens") is not None:
                budget = int(anth_think["budget_tokens"])
        elif t_mode == "disabled":
            enable = False

    return enable, max(256, budget)


def _resolve_thinking_and_effort(
    body: Dict[str, Any],
    default_budget: int,
    *,
    is_qwen4: bool = False,
    max_tokens: int = DEFAULT_AGENT_MAX_TOKENS,
    has_tools: bool = False,
) -> Tuple[bool, int, Optional[str]]:
    """Resolves `(enable_thinking, thinking_budget, raw_reasoning_effort)` with Qwen4 adaptive-thinking defaults."""
    ct_kwargs = body.get("chat_template_kwargs") or {}
    anth_think = body.get("thinking")
    has_explicit_enable = ("enable_thinking" in body) or ("enable_thinking" in ct_kwargs)
    raw_effort_val = (
        body.get("reasoning_effort")
        if body.get("reasoning_effort") is not None
        else ct_kwargs.get("reasoning_effort")
    )
    effort = str(raw_effort_val or "").strip().lower()
    has_explicit_anth = isinstance(anth_think, dict) and ("type" in anth_think)

    if has_explicit_enable:
        enable = bool(body.get("enable_thinking", ct_kwargs.get("enable_thinking")))
    elif is_qwen4 and not effort and not has_explicit_anth:
        # Qwen4 trains with adaptive thinking ON (`reasoning_effort='high'`) by default;
        # only auto-suppress on tiny non-tool auxiliary calls (e.g. `max_tokens <= 256` title generation).
        enable = not (int(max_tokens) <= 256 and not has_tools)
    else:
        enable = False

    budget = int(body.get("thinking_token_budget") or ct_kwargs.get("thinking_token_budget") or default_budget)

    if effort in _EFFORT_TO_BUDGET:
        enable = True
        if body.get("thinking_token_budget") is None and ct_kwargs.get("thinking_token_budget") is None:
            budget = _EFFORT_TO_BUDGET[effort]
    elif effort in ("none", "off"):
        enable = False

    if isinstance(anth_think, dict):
        t_mode = str(anth_think.get("type", "disabled")).lower()
        if t_mode == "enabled":
            enable = True
            if anth_think.get("budget_tokens") is not None:
                budget = int(anth_think["budget_tokens"])
        elif t_mode == "disabled":
            enable = False

    return enable, max(256, budget), (effort or None)


def _format_sse_event(event_name: str, payload: Dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


class _PriorityAsyncLock:
    """Two-lane asyncio GPU lock (`priority=0` interactive/streaming/tools, `priority=1` background one-shots).
    Waiters acquire in `(priority, fifo_seq)` order so interactive turns jump ahead of queued background
    auxiliary calls (`title_generation`, `compression`, `session_search`) on single-GPU deployments.
    """

    def __init__(self) -> None:
        self._locked: bool = False
        self._seq: int = 0
        self._waiters: List[Tuple[int, int, asyncio.Future[None]]] = []

    @contextlib.asynccontextmanager
    async def acquire(self, priority: int = 0):
        if not self._locked and not self._waiters:
            self._locked = True
        else:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            self._seq += 1
            heapq.heappush(self._waiters, (int(priority), self._seq, fut))
            try:
                await fut
            except BaseException:
                if not fut.done():
                    fut.cancel()
                else:
                    self._release()
                raise
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._locked = False


def create_openai_web_app(
    engine: TensorMMUEngine,
    api_key: Optional[str] = None,
    fail_livez_on_error: bool = False,
) -> web.Application:
    gpu_lock = _PriorityAsyncLock()
    batch_scheduler = MultiAgentBatchScheduler(engine=engine, gpu_lock=gpu_lock)
    engine.batch_scheduler = batch_scheduler
    auth_protected_prefixes = ("/v1/", "/chat/", "/completions", "/messages", "/models")

    @web.middleware
    async def cors_and_auth_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.method == "OPTIONS":
            resp: web.StreamResponse = web.Response(status=204)
        else:
            if api_key and request.path.startswith(auth_protected_prefixes):
                auth_hdr = request.headers.get("Authorization", "")
                x_api = request.headers.get("x-api-key", "")
                valid = (auth_hdr == f"Bearer {api_key}") or (x_api == api_key)
                if not valid:
                    if "messages" in request.path:
                        return web.json_response(
                            {"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key."}},
                            status=401,
                        )
                    return web.json_response(
                        {"error": {"message": "Invalid API key.", "type": "invalid_request_error", "code": "invalid_api_key"}},
                        status=401,
                    )
            try:
                resp = await handler(request)
            except web.HTTPException:
                raise
            except Exception as exc:
                import traceback

                traceback.print_exc()
                if "messages" in request.path:
                    resp = web.json_response(
                        {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
                        status=500,
                    )
                else:
                    resp = web.json_response(
                        {"error": {"message": str(exc), "type": "server_error", "code": "internal_error"}},
                        status=500,
                    )

        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = (
            "Authorization, x-api-key, anthropic-version, anthropic-beta, Content-Type, X-Requested-With"
        )
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    app = web.Application(middlewares=[cors_and_auth_middleware], client_max_size=32 * 1024 * 1024)

    def _not_ready_response(anthropic_format: bool = False) -> web.Response:
        pct = f" ({engine.lifecycle_progress_pct:.1f}%)" if engine.lifecycle_progress_pct is not None else ""
        msg = (
            f"TensorMMU server is not ready yet [state={engine.lifecycle_state}{pct}]: "
            f"{engine.lifecycle_detail}"
        )
        headers = {"Retry-After": "10"}
        if anthropic_format:
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": msg,
                    },
                    "state": engine.lifecycle_state,
                    "progress_pct": engine.lifecycle_progress_pct,
                },
                status=503,
                headers=headers,
            )
        return web.json_response(
            {
                "error": {
                    "message": msg,
                    "type": "server_error",
                    "code": "model_not_ready",
                    "state": engine.lifecycle_state,
                    "progress_pct": engine.lifecycle_progress_pct,
                }
            },
            status=503,
            headers=headers,
        )

    async def handle_playground(_request: web.Request) -> web.Response:
        return web.Response(text=_PLAYGROUND_HTML, content_type="text/html")

    async def handle_about(_request: web.Request) -> web.Response:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        about_path = os.path.join(repo_root, "docs", "index.html")
        if os.path.isfile(about_path):
            with open(about_path, "r", encoding="utf-8") as f:
                return web.Response(text=f.read(), content_type="text/html")
        return web.Response(text="TensorMMU docs/index.html not found.", status=404)

    async def handle_livez(_request: web.Request) -> web.Response:
        failed = engine.lifecycle_state == "failed"
        http_code = 500 if (failed and fail_livez_on_error) else 200
        return web.json_response(
            {
                "alive": not (failed and fail_livez_on_error),
                "ready": engine.is_ready,
                "state": engine.lifecycle_state,
                "detail": engine.lifecycle_detail,
                "progress_pct": engine.lifecycle_progress_pct,
                "error": engine.lifecycle_error,
            },
            status=http_code,
        )

    async def handle_readyz(_request: web.Request) -> web.Response:
        if engine.is_ready:
            return web.json_response(
                {
                    "ready": True,
                    "state": "ready",
                    "active_model": engine.active_model_id,
                    "cuda_graph_mode": engine.status_dict().get("cuda_graph_mode"),
                },
                status=200,
            )
        return web.json_response(
            {
                "ready": False,
                "state": engine.lifecycle_state,
                "detail": engine.lifecycle_detail,
                "progress_pct": engine.lifecycle_progress_pct,
                "error": engine.lifecycle_error,
            },
            status=503,
            headers={"Retry-After": "10"},
        )

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(engine.status_dict())

    async def handle_models(_request: web.Request) -> web.Response:
        discovered = _discover_nvm_cartridges(engine.checkpoints_dir, engine.active_nvm_dir)
        seen_paths: Set[str] = set()
        models_list: List[Dict[str, Any]] = []
        created_ts = int(time.time())

        if engine.active_model_id:
            models_list.append(
                {
                    "id": engine.active_model_id,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "tensormmu",
                    "active": engine.is_ready,
                    "ready": engine.is_ready,
                    "state": engine.lifecycle_state,
                    "nvm_dir": engine.active_nvm_dir,
                }
            )
            if engine.active_nvm_dir:
                seen_paths.add(engine.active_nvm_dir)

        for mid, path in discovered.items():
            if path in seen_paths or mid.endswith(".nvm") or mid.endswith(".tmmu"):
                continue
            seen_paths.add(path)
            models_list.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "tensormmu",
                    "active": False,
                    "ready": True,
                    "state": "available",
                    "nvm_dir": path,
                }
            )

        return web.json_response({"object": "list", "data": models_list})

    async def handle_nvm_config(request: web.Request) -> web.Response:
        body = await request.json()
        async with gpu_lock.acquire(priority=0):
            loop = asyncio.get_running_loop()
            if "nvm_dir" in body and body["nvm_dir"]:
                if body.get("max_batch_size") is not None:
                    batch_scheduler.set_max_batch_size(int(body["max_batch_size"]))
                st = await loop.run_in_executor(
                    None,
                    lambda: engine.load_cartridge(
                        nvm_dir=str(body["nvm_dir"]),
                        vm_mode=str(body.get("vm_mode", engine.vm_mode)),
                        tlb_slots=int(body["tlb_slots"]) if body.get("tlb_slots") is not None else None,
                        tlb_strategy=body.get("tlb_strategy"),
                        page_storage=body.get("page_storage"),
                        draft_mode=body.get("draft_mode"),
                        dflash_model=body.get("dflash_model"),
                    ),
                )
            else:
                if not engine.is_ready:
                    return _not_ready_response(anthropic_format=False)
                if body.get("max_batch_size") is not None:
                    batch_scheduler.set_max_batch_size(int(body["max_batch_size"]))
                st = await loop.run_in_executor(
                    None,
                    lambda: engine.update_runtime_config(
                        vm_mode=body.get("vm_mode"),
                        tlb_slots=int(body["tlb_slots"]) if body.get("tlb_slots") is not None else None,
                        tlb_strategy=body.get("tlb_strategy"),
                        draft_mode=body.get("draft_mode"),
                        confidence_gated_moe=body.get("confidence_gated_moe"),
                        dflash_block_size=int(body["dflash_block_size"]) if body.get("dflash_block_size") is not None else None,
                        dflash_adaptive=bool(body["dflash_adaptive"]) if body.get("dflash_adaptive") is not None else None,
                        mtp_warm_k=int(body["mtp_warm_k"]) if body.get("mtp_warm_k") is not None else None,
                        gdn_in_proj_dtype=str(body["gdn_in_proj_dtype"]) if body.get("gdn_in_proj_dtype") is not None else None,
                    ),
                )
        return web.json_response(st)

    async def _resolve_or_swap_model(requested_model: Optional[str], priority: int = 0) -> str:
        if not requested_model or requested_model in (
            "default",
            engine.active_model_id,
            f"{engine.active_model_id}.nvm",
            f"{engine.active_model_id}.tmmu",
        ) or not engine.auto_swap_model:
            return engine.active_model_id
        async with gpu_lock.acquire(priority=priority):
            return await _maybe_swap_model_locked(requested_model)

    async def _maybe_swap_model_locked(requested_model: Optional[str]) -> str:
        if not requested_model or requested_model in (
            "default",
            engine.active_model_id,
            f"{engine.active_model_id}.nvm",
            f"{engine.active_model_id}.tmmu",
        ):
            return engine.active_model_id
        if not engine.auto_swap_model:
            return engine.active_model_id
        discovered = _discover_nvm_cartridges(engine.checkpoints_dir, engine.active_nvm_dir)
        target_dir = discovered.get(requested_model)
        if target_dir and os.path.abspath(target_dir) != engine.active_nvm_dir:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: engine.load_cartridge(nvm_dir=target_dir))
        return engine.active_model_id

    # -----------------------------------------------------------------------
    # OpenAI `/v1/chat/completions` (JSON + SSE + Native Tool Calling)
    # -----------------------------------------------------------------------
    async def handle_chat_completions(request: web.Request) -> web.StreamResponse:
        if not engine.is_ready:
            return _not_ready_response(anthropic_format=False)

        body = await request.json()
        messages = body.get("messages")
        if not messages or not isinstance(messages, list):
            return web.json_response(
                {"error": {"message": "`messages` must be a non-empty list.", "type": "invalid_request_error"}},
                status=400,
            )

        req_model = body.get("model")
        stream = bool(body.get("stream", False))
        temperature, top_p, top_k, repetition_penalty, presence_penalty, frequency_penalty = resolve_sampling_params(body)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or engine.default_max_tokens)
        seed = body.get("seed")
        raw_stop = body.get("stop")
        stop_strings = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else [])
        raw_tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        allowed_tool_names = extract_allowed_tool_names(raw_tools, tool_choice=tool_choice)
        enable_thinking, thinking_budget = _resolve_thinking_options(body, engine.default_thinking_budget)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        req_mtp_k = int(body["mtp_draft_k"]) if body.get("mtp_draft_k") is not None else None
        req_mtp_conf = float(body["mtp_min_conf"]) if body.get("mtp_min_conf") is not None else None
        req_response_format = body.get("response_format") if isinstance(body.get("response_format"), dict) else None

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        req_priority = 1 if (not allowed_tool_names and not stream and len(messages) <= 2) else 0

        batch_scheduler.in_flight_http_requests += 1
        try:
            if not stream:
                model_id = await _resolve_or_swap_model(req_model, priority=req_priority)
                enable_thinking, thinking_budget, eff_effort = _resolve_thinking_and_effort(
                    body,
                    engine.default_thinking_budget,
                    is_qwen4=engine.qwen4_formatter is not None,
                    max_tokens=max_tokens,
                    has_tools=bool(allowed_tool_names),
                )
                if messages_have_images(messages):
                    async with gpu_lock.acquire(priority=req_priority):
                        try:
                            prompt_ids, tools_active, mm_bundle = await asyncio.get_running_loop().run_in_executor(
                                None,
                                lambda: engine.prepare_chat_prompt(
                                    messages,
                                    tools=raw_tools,
                                    tool_choice=tool_choice,
                                    enable_thinking=enable_thinking,
                                    reasoning_effort=eff_effort,
                                ),
                            )
                        except ValueError as ve:
                            return web.json_response(
                                {"error": {"message": str(ve), "type": "invalid_request_error"}},
                                status=400,
                            )
                        req_shared_len = engine._last_shared_prefix_len
                        prompt_tok_cnt = int(prompt_ids.shape[-1])
                        is_oneshot_aux = False
                        stats, finish_reason = await asyncio.get_running_loop().run_in_executor(
                            None,
                            lambda: engine.generate_streaming_sync(
                                prompt_ids=prompt_ids,
                                max_new_tokens=max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                repetition_penalty=repetition_penalty,
                                presence_penalty=presence_penalty,
                                frequency_penalty=frequency_penalty,
                                stop_strings=stop_strings,
                                seed=seed,
                                enable_thinking=enable_thinking,
                                thinking_token_budget=thinking_budget,
                                tools_active=tools_active,
                                shared_prefix_len=req_shared_len,
                                admit_prefix_cache=True,
                                freeze_l1_promotion=False,
                                mtp_draft_k=req_mtp_k,
                                mtp_min_conf=req_mtp_conf,
                                response_format=req_response_format,
                                multimodal_bundle=mm_bundle,
                            ),
                        )
                else:
                    prompt_ids, tools_active = engine.format_chat_prompt_ids(
                        messages,
                        tools=raw_tools,
                        tool_choice=tool_choice,
                        enable_thinking=enable_thinking,
                        reasoning_effort=eff_effort,
                    )
                    req_shared_len = engine._last_shared_prefix_len
                    prompt_tok_cnt = int(prompt_ids.shape[-1])
                    is_oneshot_aux = (not tools_active) and (len(messages) <= 2) and (max_tokens <= 64) and (prompt_tok_cnt < 1024)
                    stats, finish_reason = await batch_scheduler.submit(
                        BatchGenTicket(
                            prompt_ids=prompt_ids,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            presence_penalty=presence_penalty,
                            frequency_penalty=frequency_penalty,
                            stop_strings=stop_strings,
                            seed=seed,
                            enable_thinking=enable_thinking,
                            thinking_token_budget=thinking_budget,
                            tools_active=tools_active,
                            shared_prefix_len=req_shared_len,
                            admit_prefix_cache=not is_oneshot_aux,
                            freeze_l1_promotion=is_oneshot_aux,
                            mtp_draft_k=req_mtp_k,
                            mtp_min_conf=req_mtp_conf,
                            response_format=req_response_format,
                            priority=req_priority,
                        )
                    )

                prompt_opened = bool(enable_thinking and engine._prompt_opens_thought_block(prompt_ids))
                reasoning_txt, answer_txt, raw_ans_spec = _split_thinking_and_answer(
                    stats.generated_ids, engine.tokenizer, prompt_opened_thought=prompt_opened
                )
                answer_txt, _ = _trim_at_stop_strings(answer_txt, stop_strings)
                parsed_tools: List[ParsedToolCall] = []
                if tools_active:
                    answer_txt, parsed_tools = parse_tool_calls_from_output(
                        answer_txt,
                        raw_with_special=raw_ans_spec,
                        allowed_tool_names=allowed_tool_names,
                        tools=raw_tools,
                    )

                msg_obj: Dict[str, Any] = {
                    "role": "assistant",
                    "content": (answer_txt if (answer_txt or not parsed_tools) else None),
                }
                if reasoning_txt and enable_thinking:
                    msg_obj["reasoning_content"] = reasoning_txt
                if parsed_tools:
                    msg_obj["tool_calls"] = [tc.to_openai_dict() for tc in parsed_tools]
                    eff_finish = "tool_calls"
                else:
                    eff_finish = finish_reason if finish_reason in ("stop", "length") else "stop"

                comp_toks = stats.emitted_tokens
                tel_obj = engine._format_telemetry(stats)
                if engine.last_request_telemetry and engine.last_request_telemetry.get("emitted_tokens") == comp_toks:
                    tel_obj = engine.last_request_telemetry
                return web.json_response(
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": eff_finish,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tok_cnt,
                            "completion_tokens": comp_toks,
                            "total_tokens": prompt_tok_cnt + comp_toks,
                        },
                        "tensormmu_telemetry": tel_obj,
                        "neuralvm_telemetry": tel_obj,
                    }
                )

            # Streaming SSE (`text/event-stream`)
            resp = web.StreamResponse(
                status=200,
                reason="OK",
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
            await resp.prepare(request)

            model_id = await _resolve_or_swap_model(req_model, priority=req_priority)
            enable_thinking, thinking_budget, eff_effort = _resolve_thinking_and_effort(
                body,
                engine.default_thinking_budget,
                is_qwen4=engine.qwen4_formatter is not None,
                max_tokens=max_tokens,
                has_tools=bool(allowed_tool_names),
            )
            mm_bundle_stream: Optional[MultimodalPrefillBundle] = None
            if messages_have_images(messages):
                async with gpu_lock.acquire(priority=req_priority):
                    prompt_ids, tools_active, mm_bundle_stream = await asyncio.get_running_loop().run_in_executor(
                        None,
                        lambda: engine.prepare_chat_prompt(
                            messages,
                            tools=raw_tools,
                            tool_choice=tool_choice,
                            enable_thinking=enable_thinking,
                            reasoning_effort=eff_effort,
                        ),
                    )
            else:
                prompt_ids, tools_active = engine.format_chat_prompt_ids(
                    messages,
                    tools=raw_tools,
                    tool_choice=tool_choice,
                    enable_thinking=enable_thinking,
                    reasoning_effort=eff_effort,
                )
            req_shared_len = engine._last_shared_prefix_len
            prompt_tok_cnt = int(prompt_ids.shape[-1])
            is_oneshot_aux = (
                mm_bundle_stream is None
                and (not tools_active)
                and (len(messages) <= 2)
                and (max_tokens <= 64)
                and (prompt_tok_cnt < 1024)
            )

            init_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            await resp.write(f"data: {json.dumps(init_chunk)}\n\n".encode("utf-8"))

            loop = asyncio.get_running_loop()
            tok_queue: asyncio.Queue[Optional[List[int]]] = asyncio.Queue()
            cancel_ev = threading.Event()
            inc_dec = _IncrementalTokenTextDecoder(engine.tokenizer)
            reason_dec = _IncrementalTokenTextDecoder(engine.tokenizer)
            tool_filter = ToolAwareStreamFilter(active=tools_active)

            thought_end_id, _ = engine._resolve_thought_close_spec(enable_thinking=True)
            thought_open_ids = engine._resolve_thought_open_token_ids()
            gemma_channel_open_id = _tok_id_or_none(engine.tokenizer, "<|channel>")
            tool_open_ids = engine._resolve_tool_open_token_ids() if tools_active else set()
            prompt_opened_thought = bool(
                thought_end_id is not None
                and enable_thinking
                and engine._prompt_opens_thought_block(prompt_ids)
            )
            in_thought = prompt_opened_thought
            saw_first_tok = False
            strip_gemma_thought_hdr = False
            gemma_hdr_buf = ""

            def _filter_stream_reason_delta(raw_r: str, final: bool) -> str:
                nonlocal strip_gemma_thought_hdr, gemma_hdr_buf
                if not enable_thinking:
                    return ""
                r_txt = raw_r.replace("<think>", "").replace("[THINK]", "").replace("<|channel>thought", "")
                if not strip_gemma_thought_hdr:
                    return r_txt
                gemma_hdr_buf += r_txt
                if gemma_hdr_buf.startswith("thought\n"):
                    out_r = gemma_hdr_buf[len("thought\n") :]
                    gemma_hdr_buf = ""
                    strip_gemma_thought_hdr = False
                    return out_r
                if not final and "thought\n".startswith(gemma_hdr_buf):
                    return ""
                if gemma_hdr_buf.startswith("thought"):
                    out_r = gemma_hdr_buf[len("thought") :].lstrip("\n")
                else:
                    out_r = gemma_hdr_buf
                gemma_hdr_buf = ""
                strip_gemma_thought_hdr = False
                return out_r

            def _push_cb(step_toks: List[int]) -> None:
                loop.call_soon_threadsafe(tok_queue.put_nowait, list(step_toks))

            async def _submit_and_close() -> Tuple[SpeculativeDecodeStats, str]:
                try:
                    return await batch_scheduler.submit(
                        BatchGenTicket(
                            prompt_ids=prompt_ids,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            presence_penalty=presence_penalty,
                            frequency_penalty=frequency_penalty,
                            stop_strings=stop_strings,
                            seed=seed,
                            enable_thinking=enable_thinking,
                            thinking_token_budget=thinking_budget,
                            tools_active=tools_active,
                            shared_prefix_len=req_shared_len,
                            admit_prefix_cache=not is_oneshot_aux,
                            freeze_l1_promotion=is_oneshot_aux,
                            mtp_draft_k=req_mtp_k,
                            mtp_min_conf=req_mtp_conf,
                            response_format=req_response_format,
                            on_step_tokens=_push_cb,
                            cancel_event=cancel_ev,
                            multimodal_bundle=mm_bundle_stream,
                            priority=req_priority,
                        )
                    )
                finally:
                    tok_queue.put_nowait(None)

            gen_fut = asyncio.create_task(_submit_and_close())

            try:
                while True:
                    try:
                        item = await asyncio.wait_for(tok_queue.get(), timeout=5.0)
                    except asyncio.TimeoutError:
                        await resp.write(b": keepalive\n\n")
                        continue
                    if item is None:
                        break
                    if not saw_first_tok and item:
                        saw_first_tok = True
                        if not in_thought and thought_end_id is not None and item[0] in thought_open_ids:
                            in_thought = True
                            if gemma_channel_open_id is not None and item[0] == gemma_channel_open_id:
                                strip_gemma_thought_hdr = True
                    ans_toks: List[int] = []
                    if in_thought:
                        end_pos = (
                            item.index(thought_end_id)
                            if (thought_end_id is not None and thought_end_id in item)
                            else None
                        )
                        tc_pos = next((i for i, t in enumerate(item) if t in tool_open_ids), None)
                        if end_pos is not None and (tc_pos is None or end_pos < tc_pos):
                            r_delta = _filter_stream_reason_delta(reason_dec.push(item[:end_pos], final=True), final=True)
                            in_thought = False
                            ans_toks = item[end_pos + 1 :]
                        elif tc_pos is not None:
                            r_delta = _filter_stream_reason_delta(reason_dec.push(item[:tc_pos], final=True), final=True)
                            in_thought = False
                            tool_filter.suppressed = True
                            ans_toks = []
                        else:
                            r_delta = _filter_stream_reason_delta(reason_dec.push(item, final=False), final=False)
                        if r_delta:
                            r_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"reasoning_content": r_delta}, "finish_reason": None}],
                            }
                            await resp.write(f"data: {json.dumps(r_chunk)}\n\n".encode("utf-8"))
                    else:
                        ans_toks = item

                    if not ans_toks or tool_filter.suppressed:
                        continue
                    tc_ans_pos = next((i for i, t in enumerate(ans_toks) if t in tool_open_ids), None)
                    if tc_ans_pos is not None:
                        pre_toks = ans_toks[:tc_ans_pos]
                        raw_delta = inc_dec.push(pre_toks, final=True)
                        delta_txt = tool_filter.push_delta(raw_delta) + tool_filter.flush()
                        tool_filter.suppressed = True
                    else:
                        raw_delta = inc_dec.push(ans_toks, final=False)
                        delta_txt = tool_filter.push_delta(raw_delta)
                    if stop_strings and delta_txt:
                        full_now = inc_dec.full_text
                        trimmed, matched = _trim_at_stop_strings(full_now, stop_strings)
                        if matched is not None:
                            excess = len(full_now) - len(trimmed)
                            delta_txt = delta_txt[:-excess] if excess < len(delta_txt) else ""
                            cancel_ev.set()
                    if delta_txt:
                        chunk_payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": delta_txt}, "finish_reason": None}],
                        }
                        await resp.write(f"data: {json.dumps(chunk_payload)}\n\n".encode("utf-8"))

                tail_txt = tool_filter.push_delta(inc_dec.push([], final=True)) + tool_filter.flush()
                if tail_txt and not stop_strings:
                    chunk_payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": tail_txt}, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(chunk_payload)}\n\n".encode("utf-8"))

                stats, finish_reason = await gen_fut
                parsed_tools = []
                if tools_active:
                    _, full_ans, raw_ans_spec = _split_thinking_and_answer(
                        stats.generated_ids,
                        engine.tokenizer,
                        prompt_opened_thought=prompt_opened_thought,
                    )
                    allow_unwrapped = bool(
                        tool_filter.suppressed
                        or "<tool_call>" in raw_ans_spec
                        or "<|tool_call>" in raw_ans_spec
                        or "<function=" in full_ans
                    )
                    _, parsed_tools = parse_tool_calls_from_output(
                        full_ans,
                        raw_with_special=raw_ans_spec,
                        allowed_tool_names=allowed_tool_names if allow_unwrapped else None,
                        tools=raw_tools,
                    )

                if parsed_tools:
                    tc_deltas = [
                        {
                            "index": idx,
                            "id": tc.call_id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_json},
                        }
                        for idx, tc in enumerate(parsed_tools)
                    ]
                    tc_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(tc_chunk)}\n\n".encode("utf-8"))
                    eff_finish = "tool_calls"
                else:
                    eff_finish = finish_reason if finish_reason in ("stop", "length") else "stop"

                fin_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": eff_finish}],
                }
                if include_usage:
                    tel_obj = engine.last_request_telemetry or engine._format_telemetry(stats)
                    fin_chunk["usage"] = {
                        "prompt_tokens": prompt_tok_cnt,
                        "completion_tokens": stats.emitted_tokens,
                        "total_tokens": prompt_tok_cnt + stats.emitted_tokens,
                    }
                    fin_chunk["tensormmu_telemetry"] = tel_obj
                    fin_chunk["neuralvm_telemetry"] = tel_obj

                await resp.write(f"data: {json.dumps(fin_chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
            except (ConnectionError, OSError, asyncio.CancelledError):
                cancel_ev.set()
                await gen_fut
                return resp

            try:
                await resp.write_eof()
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass
            return resp
        finally:
            batch_scheduler.in_flight_http_requests = max(0, batch_scheduler.in_flight_http_requests - 1)

    # -----------------------------------------------------------------------
    # Anthropic `/v1/messages` & `/v1/messages/count_tokens` (Claude Code / SDK)
    # -----------------------------------------------------------------------
    async def handle_anthropic_count_tokens(request: web.Request) -> web.Response:
        if not engine.is_ready:
            return _not_ready_response(anthropic_format=True)
        body = await request.json()
        anth_msgs = body.get("messages") or []
        canon_msgs = anthropic_messages_to_openai(body.get("system"), anth_msgs)
        async with gpu_lock.acquire(priority=0):
            if not engine.is_ready:
                return _not_ready_response(anthropic_format=True)
            enable_thinking, _, eff_effort = _resolve_thinking_and_effort(
                body,
                engine.default_thinking_budget,
                is_qwen4=engine.qwen4_formatter is not None,
                max_tokens=int(body.get("max_tokens") or engine.default_max_tokens),
                has_tools=bool(body.get("tools")),
            )
            prompt_ids, _ = engine.format_chat_prompt_ids(
                canon_msgs,
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
                enable_thinking=enable_thinking,
                reasoning_effort=eff_effort,
            )
        return web.json_response({"input_tokens": int(prompt_ids.shape[-1])})

    async def handle_anthropic_messages(request: web.Request) -> web.StreamResponse:
        if not engine.is_ready:
            return _not_ready_response(anthropic_format=True)

        body = await request.json()
        anth_msgs = body.get("messages")
        if not anth_msgs or not isinstance(anth_msgs, list):
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "`messages` is required."}},
                status=400,
            )

        req_model = body.get("model")
        stream = bool(body.get("stream", False))
        temperature, top_p, top_k, repetition_penalty, presence_penalty, frequency_penalty = resolve_sampling_params(body)
        max_tokens = int(body.get("max_tokens") or engine.default_max_tokens)
        stop_strings = list(body.get("stop_sequences") or [])
        raw_tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        allowed_tool_names = extract_allowed_tool_names(raw_tools, tool_choice=tool_choice)
        enable_thinking, thinking_budget = _resolve_thinking_options(body, engine.default_thinking_budget)
        req_mtp_k = int(body["mtp_draft_k"]) if body.get("mtp_draft_k") is not None else None
        req_mtp_conf = float(body["mtp_min_conf"]) if body.get("mtp_min_conf") is not None else None

        canon_msgs = anthropic_messages_to_openai(body.get("system"), anth_msgs)
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        req_priority = 1 if (not allowed_tool_names and not stream and len(canon_msgs) <= 2) else 0

        if not stream:
            async with gpu_lock.acquire(priority=req_priority):
                if not engine.is_ready:
                    return _not_ready_response(anthropic_format=True)
                model_id = await _maybe_swap_model_locked(req_model)
                enable_thinking, thinking_budget, eff_effort = _resolve_thinking_and_effort(
                    body,
                    engine.default_thinking_budget,
                    is_qwen4=engine.qwen4_formatter is not None,
                    max_tokens=max_tokens,
                    has_tools=bool(allowed_tool_names),
                )
                try:
                    prompt_ids, tools_active, mm_bundle_anth = await asyncio.get_running_loop().run_in_executor(
                        None,
                        lambda: engine.prepare_chat_prompt(
                            canon_msgs,
                            tools=raw_tools,
                            tool_choice=tool_choice,
                            enable_thinking=enable_thinking,
                            reasoning_effort=eff_effort,
                        ),
                    )
                except ValueError as ve:
                    return web.json_response(
                        {"type": "error", "error": {"type": "invalid_request_error", "message": str(ve)}},
                        status=400,
                    )
                in_toks = int(prompt_ids.shape[-1])
                is_oneshot_aux = (
                    mm_bundle_anth is None
                    and (not tools_active)
                    and (len(canon_msgs) <= 2)
                    and (max_tokens <= 64)
                    and (in_toks < 1024)
                )
                loop = asyncio.get_running_loop()
                stats, finish_reason = await loop.run_in_executor(
                    None,
                    lambda: engine.generate_streaming_sync(
                        prompt_ids=prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        stop_strings=stop_strings,
                        enable_thinking=enable_thinking,
                        thinking_token_budget=thinking_budget,
                        tools_active=tools_active,
                        admit_prefix_cache=not is_oneshot_aux,
                        freeze_l1_promotion=is_oneshot_aux,
                        mtp_draft_k=req_mtp_k,
                        mtp_min_conf=req_mtp_conf,
                        multimodal_bundle=mm_bundle_anth,
                    ),
                )

            prompt_opened_anth = bool(enable_thinking and engine._prompt_opens_thought_block(prompt_ids))
            reasoning_txt, answer_txt, raw_ans_spec = _split_thinking_and_answer(
                stats.generated_ids, engine.tokenizer, prompt_opened_thought=prompt_opened_anth
            )
            answer_txt, matched_stop = _trim_at_stop_strings(answer_txt, stop_strings)
            parsed_tools = []
            if tools_active:
                answer_txt, parsed_tools = parse_tool_calls_from_output(
                    answer_txt,
                    raw_with_special=raw_ans_spec,
                    allowed_tool_names=allowed_tool_names,
                    tools=raw_tools,
                )

            content_blocks: List[Dict[str, Any]] = []
            if reasoning_txt and enable_thinking:
                content_blocks.append({"type": "thinking", "thinking": reasoning_txt, "signature": "tensormmu"})
            if answer_txt or not parsed_tools:
                content_blocks.append({"type": "text", "text": answer_txt})
            for tc in parsed_tools:
                content_blocks.append(tc.to_anthropic_block())

            if parsed_tools:
                stop_reason = "tool_use"
            elif matched_stop is not None:
                stop_reason = "stop_sequence"
            elif finish_reason == "length":
                stop_reason = "max_tokens"
            else:
                stop_reason = "end_turn"

            return web.json_response(
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model or model_id,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop,
                    "usage": {
                        "input_tokens": in_toks,
                        "output_tokens": stats.emitted_tokens,
                    },
                }
            )

        # Anthropic Streaming SSE (`event: ...`)
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        async with gpu_lock.acquire(priority=req_priority):
            model_id = await _maybe_swap_model_locked(req_model)
            enable_thinking, thinking_budget, eff_effort = _resolve_thinking_and_effort(
                body,
                engine.default_thinking_budget,
                is_qwen4=engine.qwen4_formatter is not None,
                max_tokens=max_tokens,
                has_tools=bool(allowed_tool_names),
            )
            prompt_ids, tools_active, mm_bundle_anth_s = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: engine.prepare_chat_prompt(
                    canon_msgs,
                    tools=raw_tools,
                    tool_choice=tool_choice,
                    enable_thinking=enable_thinking,
                    reasoning_effort=eff_effort,
                ),
            )
            in_toks = int(prompt_ids.shape[-1])
            is_oneshot_aux = (
                mm_bundle_anth_s is None
                and (not tools_active)
                and (len(canon_msgs) <= 2)
                and (max_tokens <= 64)
                and (in_toks < 1024)
            )
            eff_model_name = req_model or model_id

            await resp.write(
                _format_sse_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": eff_model_name,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": in_toks, "output_tokens": 0},
                        },
                    },
                )
            )

            loop = asyncio.get_running_loop()
            tok_queue: asyncio.Queue[Optional[List[int]]] = asyncio.Queue()
            cancel_ev = threading.Event()
            inc_dec = _IncrementalTokenTextDecoder(engine.tokenizer)
            reason_dec = _IncrementalTokenTextDecoder(engine.tokenizer)
            tool_filter = ToolAwareStreamFilter(active=tools_active)

            thought_end_id, _ = engine._resolve_thought_close_spec(enable_thinking=True)
            thought_open_ids = engine._resolve_thought_open_token_ids()
            gemma_channel_open_id = _tok_id_or_none(engine.tokenizer, "<|channel>")
            tool_open_ids = engine._resolve_tool_open_token_ids() if tools_active else set()
            prompt_opened_thought = bool(
                thought_end_id is not None
                and enable_thinking
                and engine._prompt_opens_thought_block(prompt_ids)
            )
            in_thought = prompt_opened_thought
            saw_first_tok = False
            strip_gemma_thought_hdr = False
            gemma_hdr_buf = ""
            cur_block_idx = 0
            thought_block_open = False
            text_block_open = False
            matched_stop: Optional[str] = None

            def _filter_anth_reason_delta(raw_r: str, final: bool) -> str:
                nonlocal strip_gemma_thought_hdr, gemma_hdr_buf
                if not enable_thinking:
                    return ""
                r_txt = raw_r.replace("<think>", "").replace("[THINK]", "").replace("<|channel>thought", "")
                if not strip_gemma_thought_hdr:
                    return r_txt
                gemma_hdr_buf += r_txt
                if gemma_hdr_buf.startswith("thought\n"):
                    out_r = gemma_hdr_buf[len("thought\n") :]
                    gemma_hdr_buf = ""
                    strip_gemma_thought_hdr = False
                    return out_r
                if not final and "thought\n".startswith(gemma_hdr_buf):
                    return ""
                if gemma_hdr_buf.startswith("thought"):
                    out_r = gemma_hdr_buf[len("thought") :].lstrip("\n")
                else:
                    out_r = gemma_hdr_buf
                gemma_hdr_buf = ""
                strip_gemma_thought_hdr = False
                return out_r

            def _push_cb(step_toks: List[int]) -> None:
                loop.call_soon_threadsafe(tok_queue.put_nowait, list(step_toks))

            def _worker() -> Tuple[SpeculativeDecodeStats, str]:
                try:
                    return engine.generate_streaming_sync(
                        prompt_ids=prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        stop_strings=stop_strings,
                        enable_thinking=enable_thinking,
                        thinking_token_budget=thinking_budget,
                        tools_active=tools_active,
                        admit_prefix_cache=not is_oneshot_aux,
                        freeze_l1_promotion=is_oneshot_aux,
                        mtp_draft_k=req_mtp_k,
                        mtp_min_conf=req_mtp_conf,
                        on_step_tokens=_push_cb,
                        cancel_event=cancel_ev,
                        multimodal_bundle=mm_bundle_anth_s,
                    )
                finally:
                    loop.call_soon_threadsafe(tok_queue.put_nowait, None)

            gen_fut = loop.run_in_executor(None, _worker)

            try:
                while True:
                    try:
                        item = await asyncio.wait_for(tok_queue.get(), timeout=5.0)
                    except asyncio.TimeoutError:
                        await resp.write(b": keepalive\n\n")
                        continue
                    if item is None:
                        break
                    if not saw_first_tok and item:
                        saw_first_tok = True
                        if not in_thought and thought_end_id is not None and item[0] in thought_open_ids:
                            in_thought = True
                            if gemma_channel_open_id is not None and item[0] == gemma_channel_open_id:
                                strip_gemma_thought_hdr = True
                    ans_toks: List[int] = []
                    if in_thought:
                        end_pos = (
                            item.index(thought_end_id)
                            if (thought_end_id is not None and thought_end_id in item)
                            else None
                        )
                        tc_pos = next((i for i, t in enumerate(item) if t in tool_open_ids), None)
                        if end_pos is not None or tc_pos is not None:
                            if end_pos is not None and (tc_pos is None or end_pos < tc_pos):
                                split_pos = end_pos
                                ans_toks = item[split_pos + 1 :]
                            else:
                                assert tc_pos is not None
                                split_pos = tc_pos
                                tool_filter.suppressed = True
                                ans_toks = []
                            r_delta = _filter_anth_reason_delta(reason_dec.push(item[:split_pos], final=True), final=True)
                            in_thought = False
                            if r_delta:
                                if not thought_block_open:
                                    await resp.write(
                                        _format_sse_event(
                                            "content_block_start",
                                            {
                                                "type": "content_block_start",
                                                "index": cur_block_idx,
                                                "content_block": {"type": "thinking", "thinking": ""},
                                            },
                                        )
                                    )
                                    thought_block_open = True
                                await resp.write(
                                    _format_sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": cur_block_idx,
                                            "delta": {"type": "thinking_delta", "thinking": r_delta},
                                        },
                                    )
                                )
                            if thought_block_open:
                                await resp.write(
                                    _format_sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": cur_block_idx,
                                            "delta": {"type": "signature_delta", "signature": "tensormmu"},
                                        },
                                    )
                                )
                                await resp.write(
                                    _format_sse_event(
                                        "content_block_stop",
                                        {"type": "content_block_stop", "index": cur_block_idx},
                                    )
                                )
                                thought_block_open = False
                                cur_block_idx += 1
                        else:
                            r_delta = _filter_anth_reason_delta(reason_dec.push(item, final=False), final=False)
                            if r_delta:
                                if not thought_block_open:
                                    await resp.write(
                                        _format_sse_event(
                                            "content_block_start",
                                            {
                                                "type": "content_block_start",
                                                "index": cur_block_idx,
                                                "content_block": {"type": "thinking", "thinking": ""},
                                            },
                                        )
                                    )
                                    thought_block_open = True
                                await resp.write(
                                    _format_sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": cur_block_idx,
                                            "delta": {"type": "thinking_delta", "thinking": r_delta},
                                        },
                                    )
                                )
                    else:
                        ans_toks = item

                    if not ans_toks or tool_filter.suppressed:
                        continue
                    tc_ans_pos = next((i for i, t in enumerate(ans_toks) if t in tool_open_ids), None)
                    if tc_ans_pos is not None:
                        pre_toks = ans_toks[:tc_ans_pos]
                        raw_delta = inc_dec.push(pre_toks, final=True)
                        delta_txt = tool_filter.push_delta(raw_delta) + tool_filter.flush()
                        tool_filter.suppressed = True
                    else:
                        raw_delta = inc_dec.push(ans_toks, final=False)
                        delta_txt = tool_filter.push_delta(raw_delta)
                    if stop_strings and delta_txt:
                        full_now = inc_dec.full_text
                        trimmed, m_stop = _trim_at_stop_strings(full_now, stop_strings)
                        if m_stop is not None:
                            matched_stop = m_stop
                            excess = len(full_now) - len(trimmed)
                            delta_txt = delta_txt[:-excess] if excess < len(delta_txt) else ""
                            cancel_ev.set()

                    if delta_txt:
                        if not text_block_open:
                            await resp.write(
                                _format_sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": cur_block_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                )
                            )
                            text_block_open = True
                        await resp.write(
                            _format_sse_event(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": cur_block_idx,
                                    "delta": {"type": "text_delta", "text": delta_txt},
                                },
                            )
                        )

                if thought_block_open:
                    await resp.write(
                        _format_sse_event("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                    )
                    thought_block_open = False
                    cur_block_idx += 1

                tail_txt = tool_filter.push_delta(inc_dec.push([], final=True)) + tool_filter.flush()
                if tail_txt and matched_stop is None:
                    if not text_block_open:
                        await resp.write(
                            _format_sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": cur_block_idx,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                        )
                        text_block_open = True
                    await resp.write(
                        _format_sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": cur_block_idx,
                                "delta": {"type": "text_delta", "text": tail_txt},
                            },
                        )
                    )

                if text_block_open:
                    await resp.write(
                        _format_sse_event("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                    )
                    text_block_open = False
                    cur_block_idx += 1

                stats, finish_reason = await gen_fut
                parsed_tools = []
                if tools_active:
                    _, full_ans, raw_ans_spec = _split_thinking_and_answer(
                        stats.generated_ids,
                        engine.tokenizer,
                        prompt_opened_thought=prompt_opened_thought,
                    )
                    allow_unwrapped = bool(
                        tool_filter.suppressed
                        or "<tool_call>" in raw_ans_spec
                        or "<|tool_call>" in raw_ans_spec
                        or "<function=" in full_ans
                    )
                    _, parsed_tools = parse_tool_calls_from_output(
                        full_ans,
                        raw_with_special=raw_ans_spec,
                        allowed_tool_names=allowed_tool_names if allow_unwrapped else None,
                        tools=raw_tools,
                    )

                if parsed_tools:
                    for tc in parsed_tools:
                        await resp.write(
                            _format_sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": cur_block_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tc.anthropic_id,
                                        "name": tc.name,
                                        "input": {},
                                    },
                                },
                            )
                        )
                        await resp.write(
                            _format_sse_event(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": cur_block_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": tc.arguments_json},
                                },
                            )
                        )
                        await resp.write(
                            _format_sse_event(
                                "content_block_stop",
                                {"type": "content_block_stop", "index": cur_block_idx},
                            )
                        )
                        cur_block_idx += 1
                    stop_reason = "tool_use"
                elif matched_stop is not None:
                    stop_reason = "stop_sequence"
                elif finish_reason == "length":
                    stop_reason = "max_tokens"
                else:
                    stop_reason = "end_turn"

                # Ensure at least one content block was emitted per Anthropic spec
                if cur_block_idx == 0:
                    await resp.write(
                        _format_sse_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    )
                    await resp.write(
                        _format_sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
                    )

                await resp.write(
                    _format_sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": matched_stop},
                            "usage": {"output_tokens": stats.emitted_tokens},
                        },
                    )
                )
                await resp.write(_format_sse_event("message_stop", {"type": "message_stop"}))
            except (ConnectionError, OSError, asyncio.CancelledError):
                cancel_ev.set()
                await gen_fut
                return resp

        try:
            await resp.write_eof()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        return resp

    # -----------------------------------------------------------------------
    # OpenAI `/v1/completions` (Legacy Text Completions)
    # -----------------------------------------------------------------------
    async def handle_completions(request: web.Request) -> web.StreamResponse:
        if not engine.is_ready:
            return _not_ready_response(anthropic_format=False)

        body = await request.json()
        prompt_raw = body.get("prompt", "")
        prompt_str = prompt_raw[0] if isinstance(prompt_raw, list) and prompt_raw else str(prompt_raw)
        req_model = body.get("model")
        stream = bool(body.get("stream", False))
        temperature, top_p, top_k, repetition_penalty, presence_penalty, frequency_penalty = resolve_sampling_params(body)
        max_tokens = int(body.get("max_tokens") or 1024)
        seed = body.get("seed")
        raw_stop = body.get("stop")
        stop_strings = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else [])

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        batch_scheduler.in_flight_http_requests += 1
        try:
            if not stream:
                model_id = await _resolve_or_swap_model(req_model, priority=1)
                prompt_ids = engine.tokenizer(prompt_str, return_tensors="pt").input_ids
                prompt_tok_cnt = int(prompt_ids.shape[-1])
                stats, finish_reason = await batch_scheduler.submit(
                    BatchGenTicket(
                        prompt_ids=prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        stop_strings=stop_strings,
                        seed=seed,
                        shared_prefix_len=0,
                        admit_prefix_cache=(prompt_tok_cnt >= engine.radix_cache.min_tokens and max_tokens > 64),
                        freeze_l1_promotion=(prompt_tok_cnt < 1024 and max_tokens <= 64),
                        priority=1,
                    )
                )
                text_out, _ = _trim_at_stop_strings(
                    engine.tokenizer.decode(stats.generated_ids, skip_special_tokens=True),
                    stop_strings,
                )
                tel_obj = engine._format_telemetry(stats)
                return web.json_response(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "text": text_out,
                                "index": 0,
                                "logprobs": None,
                                "finish_reason": finish_reason if finish_reason in ("stop", "length") else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tok_cnt,
                            "completion_tokens": stats.emitted_tokens,
                            "total_tokens": prompt_tok_cnt + stats.emitted_tokens,
                        },
                        "tensormmu_telemetry": tel_obj,
                        "neuralvm_telemetry": tel_obj,
                    }
                )

            resp = web.StreamResponse(
                status=200,
                reason="OK",
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await resp.prepare(request)

            model_id = await _resolve_or_swap_model(req_model, priority=0)
            prompt_ids = engine.tokenizer(prompt_str, return_tensors="pt").input_ids
            loop = asyncio.get_running_loop()
            tok_queue: asyncio.Queue[Optional[List[int]]] = asyncio.Queue()
            cancel_ev = threading.Event()
            inc_dec = _IncrementalTokenTextDecoder(engine.tokenizer)

            def _push_cb(step_toks: List[int]) -> None:
                loop.call_soon_threadsafe(tok_queue.put_nowait, list(step_toks))

            async def _submit_cmpl_and_close() -> Tuple[SpeculativeDecodeStats, str]:
                try:
                    return await batch_scheduler.submit(
                        BatchGenTicket(
                            prompt_ids=prompt_ids,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            presence_penalty=presence_penalty,
                            frequency_penalty=frequency_penalty,
                            stop_strings=stop_strings,
                            seed=seed,
                            shared_prefix_len=0,
                            on_step_tokens=_push_cb,
                            cancel_event=cancel_ev,
                            priority=0,
                        )
                    )
                finally:
                    tok_queue.put_nowait(None)

            gen_fut = asyncio.create_task(_submit_cmpl_and_close())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(tok_queue.get(), timeout=5.0)
                    except asyncio.TimeoutError:
                        await resp.write(b": keepalive\n\n")
                        continue
                    if item is None:
                        break
                    delta_txt = inc_dec.push(item, final=False)
                    if delta_txt:
                        chunk_payload = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"text": delta_txt, "index": 0, "logprobs": None, "finish_reason": None}],
                        }
                        await resp.write(f"data: {json.dumps(chunk_payload)}\n\n".encode("utf-8"))
                _, finish_reason = await gen_fut
                fin_chunk = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}],
                }
                await resp.write(f"data: {json.dumps(fin_chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
            except (ConnectionError, OSError, asyncio.CancelledError):
                cancel_ev.set()
                await gen_fut
                return resp

            try:
                await resp.write_eof()
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass
            return resp
        finally:
            batch_scheduler.in_flight_http_requests = max(0, batch_scheduler.in_flight_http_requests - 1)

    # UI & Docs
    app.router.add_get("/", handle_playground)
    app.router.add_get("/about", handle_about)

    # Kubernetes Liveness / Readiness & Telemetry
    app.router.add_get("/livez", handle_livez)
    app.router.add_get("/healthz", handle_livez)
    app.router.add_get("/health/live", handle_livez)
    app.router.add_get("/readyz", handle_readyz)
    app.router.add_get("/health/ready", handle_readyz)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/tmmu/status", handle_health)
    app.router.add_post("/v1/tmmu/config", handle_nvm_config)
    app.router.add_get("/v1/nvm/status", handle_health)
    app.router.add_post("/v1/nvm/config", handle_nvm_config)

    # OpenAI Compatible Endpoints
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_post("/completions", handle_completions)

    # Anthropic Compatible Endpoints (Claude Code, Anthropic SDK, Oh My Pi)
    app.router.add_post("/v1/messages", handle_anthropic_messages)
    app.router.add_post("/messages", handle_anthropic_messages)
    app.router.add_post("/v1/messages/count_tokens", handle_anthropic_count_tokens)
    app.router.add_post("/messages/count_tokens", handle_anthropic_count_tokens)
    return app


create_tensormmu_web_app = create_openai_web_app
