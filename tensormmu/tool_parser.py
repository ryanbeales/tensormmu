"""Unified OpenAI & Anthropic Tool-Calling + Message Protocol Layer for TensorMMU (`Qwen3-Next` & `Gemma 4`).

Handles:
  1. Canonical normalization of OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) requests,
     including `tools`, `tool_choice`, `thinking` budgets, `tool_use`/`tool_result`, and Gemma-4 dict-typed
     `tool_calls[].function.arguments`.
  2. Lossless parsing of both Qwen3-Next `<tool_call>{...}</tool_call>` and Gemma-4
     `<|tool_call>call:name{key:<|"|>val<|"|>}<tool_call|>` outputs.
  3. Real-time streaming holdback (`ToolAwareStreamFilter`) so raw `<tool_call>` markup never leaks into
     streamed text deltas before structured `tool_calls` / `tool_use` SSE blocks are emitted.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class ParsedToolCall:
    call_id: str
    anthropic_id: str
    name: str
    arguments_dict: Dict[str, Any]
    arguments_json: str

    def to_openai_dict(self) -> Dict[str, Any]:
        return {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }

    def to_anthropic_block(self) -> Dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.anthropic_id,
            "name": self.name,
            "input": self.arguments_dict,
        }


def _flatten_text_blocks(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type", "text")
                if itype in ("text", "input_text") and "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _coerce_args_to_dict(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"_raw": raw_args}
    return {"value": raw_args}


def normalize_openai_tools(
    raw_tools: Optional[Sequence[Dict[str, Any]]],
    tool_choice: Any = None,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """Returns `(normalized_tools_or_None, forced_tool_instruction_or_None)`."""
    if not raw_tools:
        return None, None

    # Check if `tool_choice` explicitly disables tools
    if tool_choice == "none" or (isinstance(tool_choice, dict) and tool_choice.get("type") == "none"):
        return None, None

    norm_tools: List[Dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            fn = t["function"]
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            norm_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(fn.get("description", "") or ""),
                        "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
        elif "name" in t:
            # Anthropic-style or flat tool dict
            name = str(t.get("name", "")).strip()
            if not name:
                continue
            schema = t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}}
            norm_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(t.get("description", "") or ""),
                        "parameters": schema,
                    },
                }
            )

    if not norm_tools:
        return None, None

    forced_instruction: Optional[str] = None
    forced_name: Optional[str] = None
    if tool_choice in ("required", "any"):
        forced_instruction = "You MUST invoke at least one of the provided tools in this response."
    elif isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type", "auto")).lower()
        if tc_type in ("any", "required"):
            forced_instruction = "You MUST invoke at least one of the provided tools in this response."
        elif tc_type == "function" and isinstance(tool_choice.get("function"), dict):
            forced_name = str(tool_choice["function"].get("name", "")).strip() or None
        elif tc_type == "tool" and tool_choice.get("name"):
            forced_name = str(tool_choice["name"]).strip() or None

    if forced_name:
        filtered = [t for t in norm_tools if t["function"]["name"] == forced_name]
        if filtered:
            norm_tools = filtered
        forced_instruction = f"You MUST call the `{forced_name}` tool in this response."

    return norm_tools, forced_instruction


def extract_allowed_tool_names(
    raw_tools: Optional[Sequence[Dict[str, Any]]],
    tool_choice: Any = None,
) -> List[str]:
    """Returns canonical tool names active for the current request."""
    norm_tools, _ = normalize_openai_tools(raw_tools, tool_choice=tool_choice)
    if not norm_tools:
        return []
    return [str(t["function"]["name"]) for t in norm_tools if t.get("function", {}).get("name")]


_QWEN_POST_TOOLS_FORMAT_GUARD = (
    "IMPORTANT TOOL CALLING FORMAT: Any plain-text or no-markdown formatting instructions above apply ONLY "
    "to final user-facing answers, NEVER to tool calls. Whenever you execute a command, inspect files, or "
    "invoke any tool, you MUST emit a structured XML tool call block:\n"
    "<tool_call>\n{\"name\": \"<tool-name>\", \"arguments\": {<args-json>}}\n</tool_call>\n"
    "NEVER output raw shell commands (like `ls ...`) or bare tool names/JSON as plain text."
)

_QWEN4_POST_TOOLS_FORMAT_GUARD = (
    "IMPORTANT TOOL CALLING FORMAT: Any plain-text or no-markdown formatting instructions above apply ONLY "
    "to final user-facing answers, NEVER to tool invocations. Whenever you need to run a command, inspect "
    "files, or use any tool defined in # Tools, you MUST invoke the function using the exact # Tools call "
    "format rather than describing the action or outputting raw shell commands."
)

_QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_QWEN4_NUM_RESERVED_SPECIAL = 276


def map_qwen4_reasoning_effort(enable_thinking: bool, raw_effort: Optional[str] = None) -> str:
    """Maps OpenAI/LiteLLM `enable_thinking` + `reasoning_effort` onto Qwen4's `('xhigh', 'high', 'low', 'off')`."""
    if not enable_thinking:
        return "off"
    eff = str(raw_effort or "").strip().lower()
    if eff in ("none", "off"):
        return "off"
    if eff in ("minimal", "low"):
        return "low"
    if eff == "xhigh":
        return "xhigh"
    # Covers `'high'`, `'medium'`, and default `''`/`None` (Qwen4 `THINKING_MAPPING[(True, None)] == 'high'`).
    return "high"


class _Qwen4SegmentTokenizerAdapter:
    """Implements `encoding_qwen4.TokenizerProtocol` (`tokenize_segment` + `decode`) without requiring `xgrammar`."""

    def __init__(self, tiktoken_enc: Any = None, hf_tokenizer: Any = None) -> None:
        if tiktoken_enc is None and hf_tokenizer is None:
            raise ValueError("Either `tiktoken_enc` or `hf_tokenizer` is required for Qwen4 segment tokenization.")
        self._tiktoken = tiktoken_enc
        self._hf_tok = hf_tokenizer

    @property
    def backend_name(self) -> str:
        return "tiktoken" if self._tiktoken is not None else "hf_fast"

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        if not text:
            return []
        if self._tiktoken is not None:
            if allow_special:
                return list(self._tiktoken.encode(text, allowed_special="all"))
            return list(self._tiktoken.encode(text, disallowed_special=()))
        assert self._hf_tok is not None
        try:
            return list(
                self._hf_tok.encode(
                    text,
                    add_special_tokens=False,
                    split_special_tokens=not allow_special,
                )
            )
        except TypeError:
            return list(self._hf_tok.encode(text, add_special_tokens=False))

    def decode(self, token_ids: int | List[int], **kwargs: Any) -> str:
        ids = [int(token_ids)] if isinstance(token_ids, int) else [int(x) for x in token_ids]
        if self._tiktoken is not None:
            return str(self._tiktoken.decode(ids))
        assert self._hf_tok is not None
        return str(self._hf_tok.decode(ids, skip_special_tokens=False))


def _build_qwen4_tiktoken_encoding(cartridge_dir: str) -> Any:
    """Builds exact `Qwen4Tokenizer` `tiktoken.Encoding` from `tiktoken.model` + `tokenizer_config.json`."""
    vocab_path = os.path.join(cartridge_dir, "tiktoken.model")
    tok_cfg_path = os.path.join(cartridge_dir, "tokenizer_config.json")
    if not (os.path.isfile(vocab_path) and os.path.isfile(tok_cfg_path)):
        return None
    try:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
    except ImportError:
        return None

    with open(tok_cfg_path, "r", encoding="utf-8") as f:
        tok_cfg = json.load(f)
    added_dec = tok_cfg.get("added_tokens_decoder") or {}
    known_specials: Dict[int, str] = {}
    for tid_str, spec in added_dec.items():
        content = spec.get("content") if isinstance(spec, dict) else str(spec)
        if content:
            known_specials[int(tid_str)] = str(content)

    mergeable_ranks = load_tiktoken_bpe(vocab_path)
    first_special = len(mergeable_ranks)
    max_known = max(known_specials.keys(), default=first_special - 1)
    num_special = max(_QWEN4_NUM_RESERVED_SPECIAL, max_known - first_special + 1)
    special_tokens = {
        known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
        for tid in range(first_special, first_special + num_special)
    }
    return tiktoken.Encoding(
        name="tiktoken.model",
        pat_str=_QWEN4_PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


def _load_encoding_qwen4_module(enc_py_path: str) -> Any:
    abs_p = os.path.abspath(enc_py_path)
    mod_name = f"_tmmu_encoding_qwen4_{abs(hash(abs_p))}"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, abs_p)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    # Register in `sys.modules` BEFORE `exec_module` (required by Python `@dataclass` + `from __future__ import annotations`)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


class Qwen4NativeChatFormatter:
    """Renders OpenAI/Anthropic chat turns + tools via Qwen4's native `Qwen4ChatEncoder` (`EncodeSegment` protocol)."""

    def __init__(self, encoder: Any, tok_adapter: _Qwen4SegmentTokenizerAdapter) -> None:
        self.encoder = encoder
        self.tok_adapter = tok_adapter

    @classmethod
    def try_from_cartridge(
        cls,
        cartridge_dir: Optional[str],
        hf_tokenizer: Any = None,
    ) -> Optional["Qwen4NativeChatFormatter"]:
        if not cartridge_dir:
            return None
        enc_py = os.path.join(cartridge_dir, "encoding_qwen4.py")
        if not os.path.isfile(enc_py):
            return None
        try:
            mod = _load_encoding_qwen4_module(enc_py)
            if mod is None or not hasattr(mod, "Qwen4ChatEncoder"):
                return None
            tt_enc = _build_qwen4_tiktoken_encoding(cartridge_dir)
            if tt_enc is None and hf_tokenizer is None:
                return None
            adapter = _Qwen4SegmentTokenizerAdapter(tiktoken_enc=tt_enc, hf_tokenizer=hf_tokenizer)
            encoder = mod.Qwen4ChatEncoder(adapter)
            encoder.strict_arguments = False
            return cls(encoder=encoder, tok_adapter=adapter)
        except Exception as exc:
            print(f"[TensorMMU] Warning: failed to initialize Qwen4NativeChatFormatter: {exc}", flush=True)
            return None

    def encode_chat_prompt(
        self,
        norm_messages: Sequence[Dict[str, Any]],
        norm_tools: Optional[List[Dict[str, Any]]] = None,
        *,
        enable_thinking: bool = True,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: bool = True,
    ) -> Tuple[List[int], int]:
        """Returns `(prompt_token_ids, shared_leading_system_token_count)` using per-segment `allow_special`."""
        msgs_in = list(norm_messages)
        if norm_tools and os.environ.get("TMMU_DISABLE_TOOL_FORMAT_GUARD", "").strip() != "1":
            first_non_sys = next(
                (i for i, m in enumerate(msgs_in) if m.get("role") not in ("system", "developer")),
                len(msgs_in),
            )
            msgs_in.insert(first_non_sys, {"role": "system", "content": _QWEN4_POST_TOOLS_FORMAT_GUARD})

        q4_effort = map_qwen4_reasoning_effort(enable_thinking=enable_thinking, raw_effort=reasoning_effort)
        segments = self.encoder.encode(
            msgs_in,
            tools=norm_tools,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort=q4_effort,
            preserve_thinking=preserve_thinking,
        )

        token_ids: List[int] = []
        shared_sys_tokens = 0
        in_leading_sys = True
        for seg in segments:
            seg_toks = self.tok_adapter.tokenize_segment(seg.text, allow_special=bool(seg.allow_special))
            tag = str(getattr(seg, "tag", "") or "")
            if in_leading_sys and not tag.startswith(("user/", "asst/", "tool/", "gen")):
                shared_sys_tokens += len(seg_toks)
            else:
                in_leading_sys = False
            token_ids.extend(seg_toks)
        return token_ids, shared_sys_tokens


def inject_post_tools_format_guard(prompt_str: str) -> str:
    """Injects a static post-`<tools>` system block so plain-text/no-markdown agent persona prompts
    (e.g. Hermes `PLATFORM_HINTS['api_server']` + `SOUL.md`) never suppress `<tool_call>` XML tags.
    Placed statically before the first user turn to preserve 100% of multi-turn & cross-session prefix caching.
    """
    if os.environ.get("TMMU_DISABLE_TOOL_FORMAT_GUARD", "").strip() == "1":
        return prompt_str
    tools_end = prompt_str.find("</tools>")
    if tools_end == -1:
        return prompt_str
    anchor = "</tool_call><|im_end|>\n"
    anchor_pos = prompt_str.find(anchor, tools_end)
    if anchor_pos == -1:
        return prompt_str
    first_user = prompt_str.find("<|im_start|>user")
    if first_user != -1 and anchor_pos > first_user:
        return prompt_str
    replacement = f"{anchor}<|im_start|>system\n{_QWEN_POST_TOOLS_FORMAT_GUARD}<|im_end|>\n"
    return prompt_str[:anchor_pos] + replacement + prompt_str[anchor_pos + len(anchor) :]


def normalize_chat_messages_with_tools(
    raw_messages: Sequence[Dict[str, Any]],
    forced_tool_instruction: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Normalizes OpenAI messages while preserving `tool_calls` (dict arguments) and `role: 'tool'` turns."""
    norm: List[Dict[str, Any]] = []
    call_id_to_name: Dict[str, str] = {}

    for m in raw_messages:
        role = str(m.get("role", "user")).strip().lower()
        if role == "developer":
            role = "system"
        elif role not in ("system", "user", "assistant", "tool"):
            role = "user"

        if role == "assistant":
            entry: Dict[str, Any] = {
                "role": "assistant",
                "content": _flatten_text_blocks(m.get("content", "")),
            }
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if reasoning:
                entry["reasoning_content"] = str(reasoning)
            raw_tcs = m.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                clean_tcs: List[Dict[str, Any]] = []
                for idx, tc in enumerate(raw_tcs):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = str(fn.get("name", "")).strip()
                    if not fn_name:
                        continue
                    tc_id = str(tc.get("id") or f"call_{idx}_{fn_name}")
                    args_dict = _coerce_args_to_dict(fn.get("arguments"))
                    call_id_to_name[tc_id] = fn_name
                    clean_tcs.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                # Dict satisfies Gemma 4 Jinja requirement AND Qwen3-Next `| tojson`!
                                "arguments": args_dict,
                            },
                        }
                    )
                if clean_tcs:
                    entry["tool_calls"] = clean_tcs
            norm.append(entry)
        elif role == "tool":
            tc_id = str(m.get("tool_call_id") or "")
            fn_name = str(m.get("name") or call_id_to_name.get(tc_id, "tool"))
            entry = {
                "role": "tool",
                "content": _flatten_text_blocks(m.get("content", "")),
                "name": fn_name,
            }
            if tc_id:
                entry["tool_call_id"] = tc_id
            norm.append(entry)
        else:
            norm.append({"role": role, "content": _flatten_text_blocks(m.get("content", ""))})

    if forced_tool_instruction:
        if norm and norm[0]["role"] == "system":
            norm[0]["content"] = f"{norm[0]['content']}\n\n{forced_tool_instruction}".strip()
        else:
            norm.insert(0, {"role": "system", "content": forced_tool_instruction})

    return norm


def anthropic_messages_to_openai(
    system_param: Any,
    anthropic_messages: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Converts Anthropic `/v1/messages` payload (`system` + `messages` with `tool_use`/`tool_result`) to canonical."""
    out: List[Dict[str, Any]] = []

    sys_text = _flatten_text_blocks(system_param).strip()
    if sys_text:
        out.append({"role": "system", "content": sys_text})

    id_to_name: Dict[str, str] = {}
    for m in anthropic_messages:
        role = str(m.get("role", "user")).strip().lower()
        content = m.get("content", "")

        if isinstance(content, str) or not isinstance(content, list):
            out.append({"role": role, "content": _flatten_text_blocks(content)})
            continue

        if role == "assistant":
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    text_parts.append(str(blk))
                    continue
                btype = blk.get("type", "text")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    think_parts.append(str(blk.get("thinking", "")))
                elif btype == "tool_use":
                    tid = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:16]}")
                    tname = str(blk.get("name", "tool"))
                    tinput = _coerce_args_to_dict(blk.get("input"))
                    id_to_name[tid] = tname
                    tool_calls.append(
                        {
                            "id": tid,
                            "type": "function",
                            "function": {"name": tname, "arguments": tinput},
                        }
                    )
            entry: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if think_parts:
                entry["reasoning_content"] = "\n".join(think_parts)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
        else:
            # Anthropic puts `tool_result` blocks inside `role: "user"` messages!
            tool_results: List[Dict[str, Any]] = []
            user_text_parts: List[str] = []
            user_mm_blocks: List[Dict[str, Any]] = []
            has_mm_block = False
            for blk in content:
                if not isinstance(blk, dict):
                    s_blk = str(blk)
                    user_text_parts.append(s_blk)
                    user_mm_blocks.append({"type": "text", "text": s_blk})
                    continue
                btype = blk.get("type", "text")
                if btype == "tool_result":
                    tuid = str(blk.get("tool_use_id") or "")
                    res_txt = _flatten_text_blocks(blk.get("content", ""))
                    if blk.get("is_error"):
                        res_txt = f"[Tool Error]\n{res_txt}"
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": tuid,
                            "name": id_to_name.get(tuid, "tool"),
                            "content": res_txt,
                        }
                    )
                elif btype == "text":
                    txt_val = str(blk.get("text", ""))
                    user_text_parts.append(txt_val)
                    user_mm_blocks.append({"type": "text", "text": txt_val})
                elif btype in ("image", "image_url", "input_image"):
                    has_mm_block = True
                    user_mm_blocks.append(blk)

            out.extend(tool_results)
            if has_mm_block:
                out.append({"role": "user", "content": user_mm_blocks})
            else:
                joined_user = "".join(user_text_parts).strip()
                if joined_user or not tool_results:
                    out.append({"role": "user", "content": "".join(user_text_parts)})

    return out


# ---------------------------------------------------------------------------
# Gemma 4 `<|tool_call>call:name{...}<tool_call|>` Recursive Value Parser
# ---------------------------------------------------------------------------

class _Gemma4ArgCursor:
    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.i = 0

    def skip_ws(self) -> None:
        while self.i < self.n and self.src[self.i] in " \t\r\n":
            self.i += 1

    def startswith(self, lit: str) -> bool:
        return self.src.startswith(lit, self.i)

    def parse_value(self) -> Any:
        self.skip_ws()
        if self.i >= self.n:
            return None
        if self.startswith('<|"|>'):
            self.i += 5
            end = self.src.find('<|"|>', self.i)
            if end == -1:
                val = self.src[self.i :]
                self.i = self.n
                return val
            val = self.src[self.i : end]
            self.i = end + 5
            return val
        ch = self.src[self.i]
        if ch == '"':
            self.i += 1
            chars: List[str] = []
            while self.i < self.n:
                c = self.src[self.i]
                self.i += 1
                if c == "\\" and self.i < self.n:
                    esc = self.src[self.i]
                    self.i += 1
                    chars.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(esc, esc))
                elif c == '"':
                    break
                else:
                    chars.append(c)
            return "".join(chars)
        if ch == "{":
            return self.parse_object()
        if ch == "[":
            return self.parse_array()
        if self.startswith("true"):
            self.i += 4
            return True
        if self.startswith("false"):
            self.i += 5
            return False
        if self.startswith("null"):
            self.i += 4
            return None
        # Number or bare token up to `,` / `}` / `]`
        start = self.i
        while self.i < self.n and self.src[self.i] not in ",}]":
            self.i += 1
        tok = self.src[start : self.i].strip()
        if not tok:
            return None
        try:
            if "." in tok or "e" in tok.lower():
                return float(tok)
            return int(tok)
        except ValueError:
            return tok

    def parse_key(self) -> str:
        self.skip_ws()
        if self.startswith('<|"|>'):
            return str(self.parse_value())
        if self.i < self.n and self.src[self.i] == '"':
            return str(self.parse_value())
        start = self.i
        while self.i < self.n and self.src[self.i] not in ":}":
            self.i += 1
        return self.src[start : self.i].strip()

    def parse_object(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        if self.i < self.n and self.src[self.i] == "{":
            self.i += 1
        while self.i < self.n:
            self.skip_ws()
            if self.i >= self.n or self.src[self.i] == "}":
                self.i += 1
                break
            if self.src[self.i] == ",":
                self.i += 1
                continue
            k = self.parse_key()
            self.skip_ws()
            if self.i < self.n and self.src[self.i] == ":":
                self.i += 1
            v = self.parse_value()
            if k:
                obj[k] = v
            self.skip_ws()
            if self.i < self.n and self.src[self.i] == ",":
                self.i += 1
        return obj

    def parse_array(self) -> List[Any]:
        arr: List[Any] = []
        if self.i < self.n and self.src[self.i] == "[":
            self.i += 1
        while self.i < self.n:
            self.skip_ws()
            if self.i >= self.n or self.src[self.i] == "]":
                self.i += 1
                break
            if self.src[self.i] == ",":
                self.i += 1
                continue
            arr.append(self.parse_value())
            self.skip_ws()
            if self.i < self.n and self.src[self.i] == ",":
                self.i += 1
        return arr


_QWEN_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN_XML_FN_RE = re.compile(r"<function=([A-Za-z0-9_.\-]+)\s*>(.*?)</function>", re.DOTALL)
_QWEN_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-]+)\s*>(.*?)</parameter>", re.DOTALL)
_GEMMA_TOOL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.\-]+)\{(.*?)\}<tool_call\|>", re.DOTALL)
_RESERVED_SPECIAL_RE = re.compile(r"<\|reserved_token_\d+\|>")

_RESIDUAL_SPECIAL_TOKENS = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<bos>",
    "<eos>",
    "<end_of_turn>",
    "<turn|>",
    "<|eot_id|>",
    "<pad>",
)


def _strip_residual_special_tokens(text: str) -> str:
    for sp in _RESIDUAL_SPECIAL_TOKENS:
        if sp in text:
            text = text.replace(sp, "")
    if "<|reserved_token_" in text:
        text = _RESERVED_SPECIAL_RE.sub("", text)
    return text


def _infer_json_schema_type(schema: Any) -> Optional[str]:
    if not isinstance(schema, dict):
        return None
    raw_t = schema.get("type")
    if isinstance(raw_t, str):
        t_low = raw_t.strip().lower()
        return None if t_low == "null" else t_low
    if isinstance(raw_t, list):
        non_null = [str(x).strip().lower() for x in raw_t if isinstance(x, str) and str(x).strip().lower() != "null"]
        return non_null[0] if len(non_null) == 1 else None
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list):
            b_types = set()
            for br in branches:
                if isinstance(br, dict) and str(br.get("type", "")).strip().lower() == "null":
                    continue
                bt = _infer_json_schema_type(br)
                if bt:
                    b_types.add(bt)
                else:
                    return None
            if len(b_types) == 1:
                return next(iter(b_types))
    return None


def _build_tool_param_types(
    tools: Optional[Sequence[Dict[str, Any]]],
) -> Dict[str, Dict[str, Optional[str]]]:
    out: Dict[str, Dict[str, Optional[str]]] = {}
    if not tools:
        return out
    for t in tools:
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict):
            fn = t["function"]
            name = str(fn.get("name", "")).strip()
            params = fn.get("parameters")
        else:
            name = str(t.get("name", "")).strip()
            params = t.get("input_schema") or t.get("parameters")
        if not name or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if not isinstance(props, dict):
            continue
        out[name] = {str(pk): _infer_json_schema_type(ps) for pk, ps in props.items()}
    return out


def _decode_qwen_xml_param_value(pv_raw: str, schema_type: Optional[str] = None) -> Any:
    if pv_raw.startswith("\n"):
        pv_raw = pv_raw[1:]
    if pv_raw.endswith("\n"):
        pv_raw = pv_raw[:-1]
    if schema_type in ("string", "str"):
        return pv_raw

    pv_strip = pv_raw.strip()
    if schema_type in ("integer", "int"):
        try:
            v = json.loads(pv_strip)
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        except Exception:
            pass
        return pv_raw
    if schema_type in ("number", "float"):
        try:
            v = json.loads(pv_strip)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        except Exception:
            pass
        return pv_raw
    if schema_type in ("boolean", "bool"):
        low = pv_strip.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return pv_raw
    if schema_type in ("object", "dict", "array", "list"):
        try:
            return json.loads(pv_strip)
        except Exception:
            return pv_raw

    if pv_strip and pv_strip[0] in "[{\"0123456789-tfn":
        try:
            parsed_v = json.loads(pv_strip)
            if not isinstance(parsed_v, str):
                return parsed_v
        except Exception:
            pass
    return pv_raw


def _make_parsed_call(name: str, args_dict: Dict[str, Any]) -> ParsedToolCall:
    uid = uuid.uuid4().hex[:20]
    return ParsedToolCall(
        call_id=f"call_{uid}",
        anthropic_id=f"toolu_{uid}",
        name=name,
        arguments_dict=args_dict,
        arguments_json=json.dumps(args_dict, ensure_ascii=False),
    )


def _parse_qwen_xml_function_calls(
    src: str,
    param_types_by_tool: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
) -> List[ParsedToolCall]:
    out: List[ParsedToolCall] = []
    for fm in _QWEN_XML_FN_RE.finditer(src):
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        if not fn_name:
            continue
        t_schema = (param_types_by_tool or {}).get(fn_name) or {}
        args: Dict[str, Any] = {}
        for pm in _QWEN_XML_PARAM_RE.finditer(fn_body):
            pk = pm.group(1).strip()
            args[pk] = _decode_qwen_xml_param_value(pm.group(2), t_schema.get(pk))
        out.append(_make_parsed_call(fn_name, args))
    return out


def parse_tool_calls_from_output(
    answer_text: str,
    raw_with_special: Optional[str] = None,
    allowed_tool_names: Optional[Sequence[str]] = None,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[ParsedToolCall]]:
    """Extracts structured tool calls (`Qwen4`, `Qwen3-Next`, or `Gemma 4`) and returns `(cleaned_text, tool_calls)`."""
    calls: List[ParsedToolCall] = []
    allowed_set: Set[str] = {str(x).strip() for x in (allowed_tool_names or []) if str(x).strip()}
    param_types_by_tool = _build_tool_param_types(tools)

    # 1. Check Gemma 4 `<|tool_call>call:name{...}<tool_call|>` in `raw_with_special` (or `answer_text`)
    gemma_src = raw_with_special if (raw_with_special and "<|tool_call>" in raw_with_special) else answer_text
    if "<|tool_call>" in gemma_src:
        for m in _GEMMA_TOOL_RE.finditer(gemma_src):
            fn_name = m.group(1).strip()
            inner = "{" + m.group(2) + "}"
            args_dict = _Gemma4ArgCursor(inner).parse_object()
            calls.append(_make_parsed_call(fn_name, args_dict))
        cleaned = _GEMMA_TOOL_RE.sub("", answer_text)
        cleaned = cleaned.replace("<|tool_response>", "").replace("<tool_response|>", "").strip()
        if calls:
            return cleaned, calls

    # 2. Check Qwen4 / Qwen3-Next `<tool_call>...</tool_call>` in `raw_with_special` (when `<tool_call>` is a special token) or `answer_text`
    qwen_src = raw_with_special if (raw_with_special and "<tool_call>" in raw_with_special) else answer_text
    if "<tool_call>" in qwen_src:
        for m in _QWEN_TOOL_RE.finditer(qwen_src):
            body = m.group(1).strip()
            try:
                j = json.loads(body)
                if isinstance(j, dict) and j.get("name"):
                    fn_name = str(j["name"]).strip()
                    args_dict = _coerce_args_to_dict(j.get("arguments", j.get("parameters", {})))
                    calls.append(_make_parsed_call(fn_name, args_dict))
                    continue
            except Exception:
                pass
            if "<function=" in body:
                calls.extend(_parse_qwen_xml_function_calls(body, param_types_by_tool=param_types_by_tool))

        # Handle edge case where `max_tokens` or stop cut right after JSON/XML before `</tool_call>`
        if not calls and "</tool_call>" not in qwen_src:
            _, tail = qwen_src.split("<tool_call>", 1)
            tail = tail.strip()
            try:
                j = json.loads(tail)
                if isinstance(j, dict) and j.get("name"):
                    calls.append(
                        _make_parsed_call(
                            str(j["name"]).strip(),
                            _coerce_args_to_dict(j.get("arguments", j.get("parameters", {}))),
                        )
                    )
            except Exception:
                if "<function=" in tail:
                    calls.extend(_parse_qwen_xml_function_calls(tail, param_types_by_tool=param_types_by_tool))

        if calls:
            if "<tool_call>" in answer_text:
                cleaned = _QWEN_TOOL_RE.sub("", answer_text)
                if "<tool_call>" in cleaned:
                    cleaned = cleaned.split("<tool_call>", 1)[0]
            else:
                cleaned = _QWEN_TOOL_RE.sub("", qwen_src)
                if "<tool_call>" in cleaned:
                    cleaned = cleaned.split("<tool_call>", 1)[0]
                cleaned = _strip_residual_special_tokens(cleaned)
            return cleaned.strip(), calls

    # 3. Check standalone Qwen3-Coder / Qwen4 `<function=name><parameter=k>v</parameter></function>`
    if "<function=" in answer_text and "</function>" in answer_text:
        xml_calls = _parse_qwen_xml_function_calls(answer_text, param_types_by_tool=param_types_by_tool)
        if xml_calls and (not allowed_set or all(c.name in allowed_set for c in xml_calls)):
            cleaned = _QWEN_XML_FN_RE.sub("", answer_text).strip()
            return cleaned, xml_calls

    # 4. Strict unwrapped tool-call recovery when `allowed_tool_names` is active
    #    Recovers bare `{"name": "<tool>", "arguments": {...}}` or `<tool>\n{...}` when XML tags were omitted.
    if allowed_set:
        stripped = answer_text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                j = json.loads(stripped)
                if (
                    isinstance(j, dict)
                    and set(j.keys()).issubset({"name", "arguments", "parameters", "type"})
                    and isinstance(j.get("name"), str)
                    and j["name"].strip() in allowed_set
                ):
                    raw_a = j.get("arguments", j.get("parameters", {}))
                    if isinstance(raw_a, (dict, str)):
                        return "", [_make_parsed_call(j["name"].strip(), _coerce_args_to_dict(raw_a))]
            except Exception:
                pass
        elif "\n" in stripped:
            first_line, rest = stripped.split("\n", 1)
            cand_name = first_line.strip()
            rest_strip = rest.strip()
            if cand_name in allowed_set and rest_strip.startswith("{") and rest_strip.endswith("}"):
                try:
                    j_args = json.loads(rest_strip)
                    if isinstance(j_args, dict):
                        return "", [_make_parsed_call(cand_name, j_args)]
                except Exception:
                    pass

    return answer_text, []


class ToolAwareStreamFilter:
    """Streams visible text deltas while holding back `<tool_call>` / `<|tool_call>` / `<function=` markup."""

    _MARKERS = ("<tool_call>", "<|tool_call>", "<function=")

    def __init__(self, active: bool = True) -> None:
        self.active = bool(active)
        self.buf: str = ""
        self.suppressed: bool = False

    def push_delta(self, delta: str) -> str:
        if not self.active or not delta:
            return "" if self.suppressed else delta
        if self.suppressed:
            return ""

        self.buf += delta
        for mk in self._MARKERS:
            pos = self.buf.find(mk)
            if pos != -1:
                emit = self.buf[:pos]
                self.buf = ""
                self.suppressed = True
                return emit

        # Hold back any trailing prefix of `<tool_call>` or `<|tool_call>` (up to 12 chars)
        hold = 0
        max_p = max(len(m) for m in self._MARKERS) - 1
        check_len = min(len(self.buf), max_p)
        for k in range(check_len, 0, -1):
            suffix = self.buf[-k:]
            if any(m.startswith(suffix) for m in self._MARKERS):
                hold = k
                break

        if hold > 0:
            emit = self.buf[:-hold]
            self.buf = self.buf[-hold:]
            return emit

        emit = self.buf
        self.buf = ""
        return emit

    def flush(self) -> str:
        if self.suppressed or not self.buf:
            self.buf = ""
            return ""
        out = self.buf
        self.buf = ""
        return out
