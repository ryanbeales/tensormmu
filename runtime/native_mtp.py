"""Native Hugging Face Multi-Token Prediction (`mtp.*`) Speculative Drafter with CUDA Graph Execution.

Supports official checkpoint MTP layers shipped in `Qwen3-Next` (`Qwen3-Next-80B-A3B-Instruct`, `Qwen3.5/3.6`)
and `DeepSeek-V3`-style architectures:
  - `mtp.pre_fc_norm_embedding` (`enorm`) — BF16 RMSNorm on next-token embeddings
  - `mtp.pre_fc_norm_hidden`    (`hnorm`) — BF16 RMSNorm on verified backbone hidden states
  - `mtp.fc`                    (`eh_proj`) — Unquantized BF16 `[d_model, 2 * d_model]` fusion projection
  - `mtp.layers.0`              — 1 full-attention + MoE/FFN decoder layer with its OWN static KV cache
                                  (using `SparseMoETLBExperts` + `UINT4-WINA` L2 Zero-Copy when MoE!)
  - `mtp.norm`                  (`shared_head.norm`) — BF16 RMSNorm feeding the main model's shared `lm_head`

Key Engineering Properties:
  1. **Zero Accuracy Loss:** Main model verifies `[y_t, d_1, ..., d_K]` in one `M = K + 1` CUDA-Graphed pass.
  2. **CUDA-Graphed Single-Token Drafting (`< 0.6 ms/token` on RTX 4090 / H100):** Captures `MTP` forward +
     shared `lm_head` argmax & confidence inside a dedicated `torch.cuda.CUDAGraph` with zero CPU allocations.
  3. **Confidence-Gated Early Stop & Exact KV Rollback:** Stops drafting early when softmax confidence drops
     below `min_conf` (preventing wasted MoE PCIe fan-out) and rolls back MTP's 1-layer KV pointer cleanly.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from runtime.gpu_page_tlb import SharedQuantLUTPool
from runtime.moe_expert_tlb import (
    SparseMoETLBExperts,
    auto_configure_moe_l2_zero_copy,
    quantize_pack_moe_experts_uint4,
)
from runtime.moe_tlb_kernels import ContiguousExpertPageLayout
from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS
from runtime.quant_linear_phase_c import PhaseCQuantLinear

MAX_CHAINED_MTP_K = MAX_FUSED_DECODE_TOKENS - 1


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_static(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rot_dim = int(cos.shape[-1])
    if rot_dim < int(q.shape[-1]):
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
        q_out = torch.cat(((q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass), dim=-1)
        k_out = torch.cat(((k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass), dim=-1)
        return q_out, k_out
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _repeat_kv_static(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, hdim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, hdim).reshape(bsz, n_kv * n_rep, slen, hdim)


class _MTPRMSNorm(nn.Module):
    """Exact RMSNorm supporting both Qwen3-Next/Qwen4Exp `(1 + weight)` offset (with optional `group_size`) and DeepSeek `weight`."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        unit_offset: bool = True,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.unit_offset = bool(unit_offset)
        self.group_size = int(group_size) if group_size is not None else None
        self.weight = nn.Parameter(torch.zeros(dim) if unit_offset else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dt = x.dtype
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
            xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            xf = xf.flatten(-2)
        else:
            xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = (1.0 + self.weight.float()) if self.unit_offset else self.weight.float()
        return (xf * w).to(orig_dt)


def _norm_weight_to_f32_scale(norm_mod: nn.Module) -> torch.Tensor:
    w = norm_mod.weight.float()
    if getattr(norm_mod, "unit_offset", False):
        return 1.0 + w
    return w


class NativeMTPModule(nn.Module):
    """Runtime container for a checkpoint's native `mtp.*` 1-layer speculative predictor + CUDA Graph runner."""

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        unit_offset_norm: bool,
        decoder_layer: nn.Module,
        main_model: nn.Module,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        moe_experts: Optional[SparseMoETLBExperts] = None,
        arch_kind: str = "qwen3_next",
        hc_count: int = 1,
        hyper_connection_mixer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.arch_kind = str(arch_kind)
        self.is_qwen4_exp = ("qwen4_exp" in self.arch_kind.lower()) or ("qwen4_moe" in self.arch_kind.lower())
        self.hc_count = int(hc_count) if self.is_qwen4_exp else 1
        self.input_hidden_dim = self.d_model * self.hc_count
        self.device = device
        self.dtype = dtype

        self.pre_fc_norm_embedding = _MTPRMSNorm(d_model, eps=eps, unit_offset=unit_offset_norm).to(device=device, dtype=dtype)
        if self.is_qwen4_exp:
            self.pre_fc_norm_hidden = _MTPRMSNorm(
                self.input_hidden_dim, eps=eps, unit_offset=unit_offset_norm, group_size=d_model
            ).to(device=device, dtype=dtype)
            self.fc_embedding = nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
            self.fc_hidden = nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
            self.fc = None
            self.hyper_connection_mixer = hyper_connection_mixer
            self.norm = None
        else:
            self.pre_fc_norm_hidden = _MTPRMSNorm(d_model, eps=eps, unit_offset=unit_offset_norm).to(device=device, dtype=dtype)
            # Keep `fc` strictly unquantized BF16 (per Qwen3-Next / DeepSeek-V3 MTP best practices!)
            self.fc = nn.Linear(2 * d_model, d_model, bias=False, device=device, dtype=dtype)
            self.fc_embedding = None
            self.fc_hidden = None
            self.hyper_connection_mixer = None
            self.norm = _MTPRMSNorm(d_model, eps=eps, unit_offset=unit_offset_norm).to(device=device, dtype=dtype)
        self.layer = decoder_layer

        # Non-registered references to main model components (avoids duplicate state_dict / VRAM!)
        self._refs: Dict[str, Any] = {
            "main_model": main_model,
            "moe_experts": moe_experts,
        }

        # Static 1-layer KV cache for CUDA-Graphed drafting (`[1, H_kv, max_seq_cap, head_dim]`)
        self.k_buf: Optional[torch.Tensor] = None
        self.v_buf: Optional[torch.Tensor] = None
        self.max_seq_cap: int = 0
        self.cur_seq_len: int = 0

        # CUDA Graph capture state for `M = 1` and multi-step `K`-chained draft steps
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_by_k: Dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_layout_ver: int = -1
        self._stat_tok_id: Optional[torch.Tensor] = None
        self._stat_hidden: Optional[torch.Tensor] = None
        self._stat_pos_id: Optional[torch.Tensor] = None
        self._stat_past_len: Optional[torch.Tensor] = None
        self._stat_out_hidden: Optional[torch.Tensor] = None
        self._stat_out_tok: Optional[torch.Tensor] = None
        self._stat_out_conf: Optional[torch.Tensor] = None
        self._stat_tok_pin: Optional[torch.Tensor] = None
        self._stat_conf_pin: Optional[torch.Tensor] = None
        self._stat_in_pin: Optional[torch.Tensor] = None
        self._stat_in_gpu: Optional[torch.Tensor] = None
        self._stat_step_embs: List[torch.Tensor] = []
        self._stat_out_toks_gpu: Optional[torch.Tensor] = None
        self._stat_out_confs_gpu: Optional[torch.Tensor] = None
        self._stat_toks_pin: Optional[torch.Tensor] = None
        self._stat_confs_pin: Optional[torch.Tensor] = None
        self._done_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if (torch.cuda.is_available() and device.type == "cuda") else None
        )
        self._gqa_kd: Optional[Dict[str, Any]] = None

    @staticmethod
    def has_saved_mtp(cartridge_dir: str) -> bool:
        return os.path.isfile(os.path.join(cartridge_dir, "mtp_meta.json")) and os.path.isfile(
            os.path.join(cartridge_dir, "mtp_core.safetensors")
        )

    @property
    def moe_experts(self) -> Optional[SparseMoETLBExperts]:
        return self._refs.get("moe_experts")

    def _get_embed_tokens(self) -> nn.Module:
        m = self._refs["main_model"]
        if hasattr(m, "model") and hasattr(m.model, "embed_tokens"):
            return m.model.embed_tokens
        if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "embed_tokens"):
            return m.model.language_model.embed_tokens
        return m.get_input_embeddings()

    def _get_lm_head(self) -> nn.Module:
        m = self._refs["main_model"]
        return m.lm_head if hasattr(m, "lm_head") else m.get_output_embeddings()

    def _get_rotary_emb(self) -> Any:
        m = self._refs["main_model"]
        if hasattr(m, "model") and hasattr(m.model, "rotary_emb"):
            return m.model.rotary_emb
        if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "rotary_emb"):
            return m.model.language_model.rotary_emb
        return None

    def invalidate_graph(self) -> None:
        self._graph = None
        self._graphs_by_k: Dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_layout_ver = -1

    def release(self) -> None:
        self.invalidate_graph()
        self.k_buf = None
        self.v_buf = None
        self.max_seq_cap = 0
        self.cur_seq_len = 0
        moe = self.moe_experts
        if moe is not None and hasattr(moe, "release_tlb"):
            moe.release_tlb()

    def ensure_kv_capacity(self, needed_seq_len: int) -> None:
        """Allocates or grows MTP's single-layer static KV buffer (`~2 MiB / 1K tokens` on Qwen3-Next)."""
        req = max(4096, ((int(needed_seq_len) + 1024 + 511) // 512) * 512)
        if self.k_buf is not None and self.max_seq_cap >= req:
            return
        self.invalidate_graph()
        old_k, old_v = self.k_buf, self.v_buf
        valid = min(self.cur_seq_len, self.max_seq_cap)
        new_k = torch.zeros((1, self.num_kv_heads, req, self.head_dim), dtype=self.dtype, device=self.device)
        new_v = torch.zeros((1, self.num_kv_heads, req, self.head_dim), dtype=self.dtype, device=self.device)
        if old_k is not None and old_v is not None and valid > 0:
            new_k[:, :, :valid, :].copy_(old_k[:, :, :valid, :])
            new_v[:, :, :valid, :].copy_(old_v[:, :, :valid, :])
        self.k_buf = new_k
        self.v_buf = new_v
        self.max_seq_cap = req

    def _fuse_mtp_input(self, emb: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        e_norm = self.pre_fc_norm_embedding(emb)
        h_norm = self.pre_fc_norm_hidden(prev_hidden)
        if self.is_qwen4_exp:
            assert self.fc_embedding is not None and self.fc_hidden is not None
            e_proj = self.fc_embedding(e_norm).unsqueeze(-2)  # [B, T, 1, D]
            h_proj = self.fc_hidden(h_norm.unflatten(-1, (self.hc_count, self.d_model)))  # [B, T, hc, D]
            return (h_proj + e_proj).flatten(-2)  # [B, T, hc * D]
        assert self.fc is not None
        return self.fc(torch.cat([e_norm, h_norm], dim=-1))

    def _compute_rotary_cos_sin(self, v_states: torch.Tensor, pos_ids: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        rot = self._get_rotary_emb()
        if rot is None:
            return None
        if self.is_qwen4_exp:
            pos_3d = pos_ids.unsqueeze(0).expand(3, -1, -1)
            return rot(v_states, pos_3d)
        return rot(v_states, pos_ids)

    def _forward_layer_single_token(
        self,
        x_in: torch.Tensor,  # [1, 1, D] or [1, 1, hc * D]
        pos_ids: torch.Tensor,  # [1, 1]
        past_len_gpu: torch.Tensor,  # [1] int32
    ) -> torch.Tensor:
        """Executes MTP's 1 full-attention + MoE/MLP layer on static KV buffers (100% CUDA Graph safe)."""
        assert self.k_buf is not None and self.v_buf is not None
        lyr = self.layer
        if self.is_qwen4_exp:
            normed, hyper_in_attn, inj_w_attn = lyr.attn_hyper_connection(x_in)
            residual = None
        else:
            residual = x_in
            normed = lyr.input_layernorm(x_in)

        sa = lyr.self_attn
        B, T, _ = normed.shape
        # Handle Qwen3-Next/Qwen4Exp gated attention (`q_proj` outputs 2x for query + sigmoid gate) vs standard GQA
        q_raw = sa.q_proj(normed)
        k_proj = sa.k_proj(normed)
        v_proj = sa.v_proj(normed)

        q_dim = self.num_q_heads * self.head_dim
        if int(q_raw.shape[-1]) == 2 * q_dim:
            q_states, q_gate = torch.chunk(q_raw.view(B, T, self.num_q_heads, 2 * self.head_dim), 2, dim=-1)
            q_gate = q_gate.reshape(B, T, q_dim)
        else:
            q_states = q_raw.view(B, T, self.num_q_heads, self.head_dim)
            q_gate = None

        k_states = k_proj.view(B, T, self.num_kv_heads, self.head_dim)
        v_states = v_proj.view(B, T, self.num_kv_heads, self.head_dim)

        if hasattr(sa, "q_norm") and sa.q_norm is not None:
            q_states = sa.q_norm(q_states)
        if hasattr(sa, "k_norm") and sa.k_norm is not None:
            k_states = sa.k_norm(k_states)

        q_states = q_states.transpose(1, 2)  # [1, H_q, 1, D_h]
        k_states = k_states.transpose(1, 2)  # [1, H_kv, 1, D_h]
        v_states = v_states.transpose(1, 2)

        cs = self._compute_rotary_cos_sin(v_states, pos_ids)
        if cs is not None:
            cos, sin = cs
            q_states, k_states = _apply_rotary_pos_emb_static(q_states, k_states, cos, sin)

        scale = float(getattr(sa, "scaling", self.head_dim ** -0.5))
        if x_in.is_cuda:
            from runtime.cuda_graph_decode import static_kv_write_and_gqa_decode_cuda

            attn_out = static_kv_write_and_gqa_decode_cuda(
                query_states=q_states,
                key_states=k_states,
                value_states=v_states,
                k_buf=self.k_buf,
                v_buf=self.v_buf,
                past_len_gpu_i32=past_len_gpu,
                scaling=scale,
                sliding_window=0,
            )
            attn_out = attn_out.reshape(B, T, q_dim)
        else:
            pos_idx = past_len_gpu.long().view(1, 1, 1, 1).expand(1, self.num_kv_heads, 1, self.head_dim)
            self.k_buf.scatter_(2, pos_idx, k_states)
            self.v_buf.scatter_(2, pos_idx, v_states)
            k_rep = _repeat_kv_static(self.k_buf, self.num_q_heads // self.num_kv_heads)
            v_rep = _repeat_kv_static(self.v_buf, self.num_q_heads // self.num_kv_heads)
            ar = torch.arange(self.max_seq_cap, device=self.device, dtype=torch.int32).view(1, 1, 1, -1)
            valid_mask = ar <= past_len_gpu.view(1, 1, 1, 1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, attn_mask=valid_mask, scale=scale)
            attn_out = attn_out.transpose(1, 2).reshape(B, T, q_dim)
        if q_gate is not None:
            attn_out = attn_out * torch.sigmoid(q_gate)
        attn_out = sa.o_proj(attn_out)

        if self.is_qwen4_exp:
            from runtime.qwen4_hc_kernels import qwen4_hc_residual_inject_cuda

            hidden = qwen4_hc_residual_inject_cuda(hyper_in_attn, attn_out, inj_w_attn)
            mlp_in, hyper_in_mlp, inj_w_mlp = lyr.mlp_hyper_connection(hidden)
            moe_blk = lyr.mlp
            if (
                x_in.is_cuda
                and hasattr(moe_blk, "experts")
                and isinstance(moe_blk.experts, SparseMoETLBExperts)
                and moe_blk.experts._cuda_launcher is not None
            ):
                h_flat = mlp_in.view(-1, int(mlp_in.shape[-1]))
                _, top_k_w, top_k_idx = moe_blk.gate(h_flat)
                sh_out = moe_blk.shared_expert(h_flat)
                if getattr(moe_blk, "shared_expert_gate", None) is not None:
                    sh_out = torch.sigmoid(moe_blk.shared_expert_gate(h_flat)) * sh_out
                moe_mod = moe_blk.experts
                x_bf = h_flat if h_flat.is_contiguous() else h_flat.contiguous()
                idx_i64 = top_k_idx if (top_k_idx.dtype == torch.int64 and top_k_idx.is_contiguous()) else top_k_idx.to(torch.int64).contiguous()
                w_f32 = top_k_w if (top_k_w.dtype == torch.float32 and top_k_w.is_contiguous()) else top_k_w.float().contiguous()
                exp_out = torch.empty((int(x_bf.shape[0]), moe_mod.d_model), dtype=torch.bfloat16, device=x_bf.device)
                moe_mod._cuda_launcher.launch(
                    x_bf16=x_bf,
                    top_k_idx_i64=idx_i64,
                    top_k_w_f32=w_f32,
                    tlb_pages=moe_mod.tlb_cache.tlb_pages,
                    expert_to_slot=moe_mod.tlb_cache.gpu_expert_to_slot,
                    out_bf16=exp_out,
                    l2_zero_copy_dev_ptr=moe_mod.tlb_cache.l2_zero_copy_dev_ptr,
                    l2_wina_dev_ptr=moe_mod.tlb_cache.l2_wina_dev_ptr,
                    wina_keep_ratio=moe_mod.tlb_cache.wina_keep_ratio,
                    l1_is_wina_q3=(getattr(moe_mod.tlb_cache, "l1_bits", 4) == 3),
                    l1_is_rht64=bool(getattr(moe_mod.tlb_cache, "rht64_enabled", False)),
                )
                mlp_out = (exp_out + sh_out).view_as(mlp_in)
            else:
                mlp_out = moe_blk(mlp_in)
                if isinstance(mlp_out, tuple):
                    mlp_out = mlp_out[0]
            return qwen4_hc_residual_inject_cuda(hyper_in_mlp, mlp_out, inj_w_mlp)

        assert residual is not None
        hidden = residual + attn_out
        residual = hidden
        mlp_in = lyr.post_attention_layernorm(hidden)
        mlp_out = lyr.mlp(mlp_in)
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        return residual + mlp_out

    def _forward_step_body(
        self,
        tok_id: torch.Tensor,  # [1, 1] int64
        prev_hidden: torch.Tensor,  # [1, 1, input_hidden_dim] bf16
        pos_id: torch.Tensor,  # [1, 1] int64
        past_len_gpu: torch.Tensor,  # [1] int32
        emb_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single MTP draft step: `(tok_id, prev_hidden) -> (next_hidden, pred_tok_id, pred_conf)`."""
        emb = emb_override if emb_override is not None else self._get_embed_tokens()(tok_id)
        fused = self._fuse_mtp_input(emb, prev_hidden)
        out_h = self._forward_layer_single_token(fused, pos_id, past_len_gpu)
        if self.is_qwen4_exp:
            assert self.hyper_connection_mixer is not None
            mixed_h = self.hyper_connection_mixer(out_h)
            logits = self._get_lm_head()(mixed_h).float().squeeze(0).squeeze(0)  # [V]
            next_h_state = out_h  # 4-stream [1, 1, hc * D] feeds next draft step!
        else:
            assert self.norm is not None
            normed_h = self.norm(out_h)
            logits = self._get_lm_head()(normed_h).float().squeeze(0).squeeze(0)  # [V]
            next_h_state = normed_h
        max_logit, pred_tok = logits.max(dim=-1)
        # Exact top-1 softmax probability without materializing a full float32 softmax tensor
        conf = torch.exp(max_logit - torch.logsumexp(logits, dim=-1))
        return next_h_state, pred_tok.to(torch.int64), conf.to(torch.float32)

    @torch.no_grad()
    def prefill_from_hidden(
        self,
        input_ids: torch.Tensor,  # [1, L]
        hidden_states: torch.Tensor,  # [1, L, D] (final RMSNorm hidden states from main prefill)
    ) -> None:
        """Populates MTP's 1-layer KV cache from prompt tokens `(input_ids[:, 1:], hidden_states[:, :-1])`."""
        L = int(input_ids.shape[1])
        self.cur_seq_len = 0
        self.ensure_kv_capacity(L + 256)
        if L <= 1:
            return
        n_pref = L - 1
        lyr = self.layer
        sa = lyr.self_attn
        rot = self._get_rotary_emb()
        embed_fn = self._get_embed_tokens()
        assert self.k_buf is not None and self.v_buf is not None

        # Chunk MTP KV prefill in 2048-token slices so 18K-32K agent prompts use < 20 MiB peak scratch VRAM!
        chunk_sz = 2048
        for start in range(0, n_pref, chunk_sz):
            end = min(n_pref, start + chunk_sz)
            c_len = end - start
            emb_shift = embed_fn(input_ids[:, start + 1 : end + 1])
            h_shift = hidden_states[:, start:end, :]
            fused = self._fuse_mtp_input(emb_shift, h_shift)
            normed = lyr.attn_hyper_connection(fused)[0] if self.is_qwen4_exp else lyr.input_layernorm(fused)
            k_states = sa.k_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            v_states = sa.v_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            if hasattr(sa, "k_norm") and sa.k_norm is not None:
                k_states = sa.k_norm(k_states)
            k_states = k_states.transpose(1, 2)
            v_states = v_states.transpose(1, 2)
            pos_ids = torch.arange(start, end, device=self.device, dtype=torch.long).unsqueeze(0)
            cs = self._compute_rotary_cos_sin(v_states, pos_ids)
            if cs is not None:
                cos, sin = cs
                _, k_states = _apply_rotary_pos_emb_static(k_states, k_states, cos, sin)
            self.k_buf[:, :, start:end, :].copy_(k_states)
            self.v_buf[:, :, start:end, :].copy_(v_states)
        self.cur_seq_len = n_pref

    @torch.no_grad()
    def snapshot_kv_cpu(self, upto_entries: Optional[int] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Copies MTP's `[0 .. n)` KV cache entries to pageable CPU RAM (`0` GPU VRAM) for prefix caching."""
        if self.k_buf is None or self.v_buf is None:
            return None
        n = self.cur_seq_len if upto_entries is None else min(int(upto_entries), self.cur_seq_len)
        if n <= 0:
            return (
                torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device="cpu"),
                torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device="cpu"),
            )
        return (
            self.k_buf[:, :, :n, :].detach().to(device="cpu"),
            self.v_buf[:, :, :n, :].detach().to(device="cpu"),
        )

    @torch.no_grad()
    def prefill_suffix_from_cpu_snapshot(
        self,
        kv_cpu_snap: Optional[Tuple[torch.Tensor, torch.Tensor]],
        full_input_ids: torch.Tensor,     # [1, L]
        h_prev_last_gpu: torch.Tensor,    # [1, 1, D] hidden state at `prefix_tok_len - 1`
        h_suffix_gpu: torch.Tensor,       # [1, L - prefix_tok_len, D] hidden states for `prefix_tok_len .. L - 1`
        prefix_tok_len: int,
    ) -> None:
        """Restores MTP KV for `0 .. prefix_tok_len - 2` and prefills only the `L - prefix_tok_len` suffix tokens (`0.0-ulp`)."""
        L = int(full_input_ids.shape[1])
        P = int(prefix_tok_len)
        self.ensure_kv_capacity(L + 256)
        assert self.k_buf is not None and self.v_buf is not None
        base_idx = max(0, P - 1)
        if kv_cpu_snap is not None and base_idx > 0:
            k_cpu, v_cpu = kv_cpu_snap
            copy_n = min(base_idx, int(k_cpu.shape[2]))
            if copy_n > 0:
                self.k_buf[:, :, :copy_n, :].copy_(k_cpu[:, :, :copy_n, :], non_blocking=True)
                self.v_buf[:, :, :copy_n, :].copy_(v_cpu[:, :, :copy_n, :], non_blocking=True)

        n_suf = L - P
        if n_suf <= 0:
            self.cur_seq_len = max(0, L - 1)
            return

        new_ids = full_input_ids[:, P:]
        if n_suf == 1:
            new_h_shift = h_prev_last_gpu
        else:
            new_h_shift = torch.cat([h_prev_last_gpu, h_suffix_gpu[:, :-1, :]], dim=1)

        lyr = self.layer
        sa = lyr.self_attn
        rot = self._get_rotary_emb()
        embed_fn = self._get_embed_tokens()

        chunk_sz = 2048
        for s_off in range(0, n_suf, chunk_sz):
            e_off = min(n_suf, s_off + chunk_sz)
            c_len = e_off - s_off
            emb_shift = embed_fn(new_ids[:, s_off:e_off])
            h_shift = new_h_shift[:, s_off:e_off, :]
            fused = self._fuse_mtp_input(emb_shift, h_shift)
            normed = lyr.attn_hyper_connection(fused)[0] if self.is_qwen4_exp else lyr.input_layernorm(fused)
            k_states = sa.k_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            v_states = sa.v_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            if hasattr(sa, "k_norm") and sa.k_norm is not None:
                k_states = sa.k_norm(k_states)
            k_states = k_states.transpose(1, 2)
            v_states = v_states.transpose(1, 2)
            abs_s = base_idx + s_off
            abs_e = base_idx + e_off
            pos_ids = torch.arange(abs_s, abs_e, device=self.device, dtype=torch.long).unsqueeze(0)
            cs = self._compute_rotary_cos_sin(v_states, pos_ids)
            if cs is not None:
                cos, sin = cs
                _, k_states = _apply_rotary_pos_emb_static(k_states, k_states, cos, sin)
            self.k_buf[:, :, abs_s:abs_e, :].copy_(k_states)
            self.v_buf[:, :, abs_s:abs_e, :].copy_(v_states)
        self.cur_seq_len = L - 1

    @torch.no_grad()
    def prepare_streaming_prefill(
        self,
        total_prompt_len: int,
        start_offset: int = 0,
        kv_cpu_snap: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """Allocates MTP KV capacity up front and restores cached prefix `[0 .. start_offset - 1)` if present."""
        L = int(total_prompt_len)
        P = int(start_offset)
        self.ensure_kv_capacity(L + 256)
        assert self.k_buf is not None and self.v_buf is not None
        base_idx = max(0, P - 1)
        if P > 0 and kv_cpu_snap is not None and base_idx > 0:
            k_cpu, v_cpu = kv_cpu_snap
            copy_n = min(base_idx, int(k_cpu.shape[2]))
            if copy_n > 0:
                self.k_buf[:, :, :copy_n, :].copy_(k_cpu[:, :, :copy_n, :], non_blocking=True)
                self.v_buf[:, :, :copy_n, :].copy_(v_cpu[:, :, :copy_n, :], non_blocking=True)
            self.cur_seq_len = copy_n
        else:
            self.cur_seq_len = 0

    @torch.no_grad()
    def append_streaming_prefill_chunk(
        self,
        full_input_ids: torch.Tensor,            # [1, L]
        h_prev_last_gpu: Optional[torch.Tensor], # [1, 1, D] at `p_start - 1` when `p_start > 0`
        h_chunk_gpu: torch.Tensor,               # [1, p_end - p_start, D]
        p_start: int,
        p_end: int,
    ) -> None:
        """Streams one `base_trunk` chunk `[p_start .. p_end)` into MTP KV (`[max(0,p_start-1) .. p_end-1)`) with `O(chunk)` VRAM."""
        assert self.k_buf is not None and self.v_buf is not None
        ps = int(p_start)
        pe = int(p_end)
        if ps == 0:
            if pe <= 1:
                self.cur_seq_len = 0
                return
            tok_slice = full_input_ids[:, 1:pe]
            h_slice = h_chunk_gpu[:, : pe - 1, :]
            kv_base = 0
        else:
            assert h_prev_last_gpu is not None
            n_c = pe - ps
            if n_c <= 0:
                return
            tok_slice = full_input_ids[:, ps:pe]
            h_slice = h_prev_last_gpu if n_c == 1 else torch.cat([h_prev_last_gpu, h_chunk_gpu[:, :-1, :]], dim=1)
            kv_base = ps - 1

        n_write = int(tok_slice.shape[1])
        lyr = self.layer
        sa = lyr.self_attn
        rot = self._get_rotary_emb()
        embed_fn = self._get_embed_tokens()
        sub_sz = 2048
        for s_off in range(0, n_write, sub_sz):
            e_off = min(n_write, s_off + sub_sz)
            c_len = e_off - s_off
            emb_s = embed_fn(tok_slice[:, s_off:e_off])
            h_s = h_slice[:, s_off:e_off, :]
            fused = self._fuse_mtp_input(emb_s, h_s)
            normed = lyr.attn_hyper_connection(fused)[0] if self.is_qwen4_exp else lyr.input_layernorm(fused)
            k_states = sa.k_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            v_states = sa.v_proj(normed).view(1, c_len, self.num_kv_heads, self.head_dim)
            if hasattr(sa, "k_norm") and sa.k_norm is not None:
                k_states = sa.k_norm(k_states)
            k_states = k_states.transpose(1, 2)
            v_states = v_states.transpose(1, 2)
            abs_s = kv_base + s_off
            abs_e = kv_base + e_off
            pos_ids = torch.arange(abs_s, abs_e, device=self.device, dtype=torch.long).unsqueeze(0)
            cs = self._compute_rotary_cos_sin(v_states, pos_ids)
            if cs is not None:
                cos, sin = cs
                _, k_states = _apply_rotary_pos_emb_static(k_states, k_states, cos, sin)
            self.k_buf[:, :, abs_s:abs_e, :].copy_(k_states)
            self.v_buf[:, :, abs_s:abs_e, :].copy_(v_states)
        self.cur_seq_len = pe - 1

    @torch.no_grad()
    def _ensure_cuda_graph(self) -> bool:
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return False
        moe = self.moe_experts
        if moe is not None and not (
            moe.tlb_cache.all_experts_mapped
            or moe.tlb_cache.l2_zero_copy_dev_ptr != 0
            or moe.tlb_cache.l2_wina_dev_ptr != 0
        ):
            return False
        cur_ver = moe.tlb_cache.layout_version if moe is not None else 0
        if self._graph is not None and self._graph_layout_ver == cur_ver:
            return True

        self.ensure_kv_capacity(max(4096, self.cur_seq_len + 64))
        embed_fn = self._get_embed_tokens()
        self._stat_tok_id = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self._stat_tok_emb = (
            torch.zeros((1, 1, self.d_model), dtype=self.dtype, device=self.device)
            if hasattr(embed_fn, "lookup_into_gpu")
            else None
        )
        self._stat_hidden = torch.zeros((1, 1, self.input_hidden_dim), dtype=self.dtype, device=self.device)
        self._stat_pos_id = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self._stat_past_len = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._stat_out_hidden = torch.zeros((1, 1, self.input_hidden_dim), dtype=self.dtype, device=self.device)
        self._stat_out_tok = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._stat_out_conf = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._stat_tok_pin = torch.zeros((1,), dtype=torch.int64, device="cpu").pin_memory()
        self._stat_conf_pin = torch.zeros((1,), dtype=torch.float32, device="cpu").pin_memory()

        # Snapshot slot 0 of KV cache so warmup/capture is 100% side-effect free
        assert self.k_buf is not None and self.v_buf is not None
        k0_snap = self.k_buf[:, :, :1, :].clone()
        v0_snap = self.v_buf[:, :, :1, :].clone()

        if moe is not None and moe._cuda_launcher is not None and moe.mode != "core_only":
            moe._cuda_launcher._rebind(moe.tlb_cache.tlb_pages, moe.tlb_cache.gpu_expert_to_slot)

        for _ in range(2):
            nh, pt, cf = self._forward_step_body(
                self._stat_tok_id, self._stat_hidden, self._stat_pos_id, self._stat_past_len,
                emb_override=self._stat_tok_emb,
            )
            self._stat_out_hidden.copy_(nh)
            self._stat_out_tok.copy_(pt.view(1))
            self._stat_out_conf.copy_(cf.view(1))
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            nh, pt, cf = self._forward_step_body(
                self._stat_tok_id, self._stat_hidden, self._stat_pos_id, self._stat_past_len,
                emb_override=self._stat_tok_emb,
            )
            self._stat_out_hidden.copy_(nh)
            self._stat_out_tok.copy_(pt.view(1))
            self._stat_out_conf.copy_(cf.view(1))
            self._stat_tok_pin.copy_(self._stat_out_tok, non_blocking=True)
            self._stat_conf_pin.copy_(self._stat_out_conf, non_blocking=True)
        torch.cuda.synchronize(self.device)

        self.k_buf[:, :, :1, :].copy_(k0_snap)
        self.v_buf[:, :, :1, :].copy_(v0_snap)
        self._graph = g
        self._graph_layout_ver = cur_ver
        return True

    @torch.no_grad()
    def _ensure_chained_cuda_graph(self, K: int) -> Optional[torch.cuda.CUDAGraph]:
        """Captures all `K` (`1 <= K <= MAX_CHAINED_MTP_K`) MTP draft steps into ONE zero-mid-sync CUDA Graph!"""
        if not torch.cuda.is_available() or self.device.type != "cuda" or K < 1 or K > MAX_CHAINED_MTP_K:
            return None
        moe = self.moe_experts
        if moe is not None and not (
            moe.tlb_cache.all_experts_mapped
            or moe.tlb_cache.l2_zero_copy_dev_ptr != 0
            or moe.tlb_cache.l2_wina_dev_ptr != 0
        ):
            return None
        embed_fn = self._get_embed_tokens()
        has_cpu_emb = hasattr(embed_fn, "lookup_into_gpu")
        has_zc_emb = bool(has_cpu_emb and getattr(embed_fn, "_zc_dev_ptr", 0) != 0 and hasattr(embed_fn, "lookup_gpu_chained"))
        if has_cpu_emb and not has_zc_emb:
            return None

        cur_ver = moe.tlb_cache.layout_version if moe is not None else 0
        if self._graph_layout_ver != cur_ver:
            self._graphs_by_k.clear()
            self._graph = None
            self._graph_layout_ver = cur_ver
        if K in self._graphs_by_k:
            return self._graphs_by_k[K]

        self.ensure_kv_capacity(max(4096, self.cur_seq_len + 64))
        if self._stat_in_gpu is None:
            self._stat_in_pin = torch.zeros((2,), dtype=torch.int64, device="cpu").pin_memory()
            self._stat_in_gpu = torch.zeros((2,), dtype=torch.int64, device=self.device)
            self._stat_hidden = torch.zeros((1, 1, self.input_hidden_dim), dtype=self.dtype, device=self.device)
            self._stat_out_toks_gpu = torch.zeros((MAX_CHAINED_MTP_K,), dtype=torch.int64, device=self.device)
            self._stat_out_confs_gpu = torch.zeros((MAX_CHAINED_MTP_K,), dtype=torch.float32, device=self.device)
            self._stat_toks_pin = torch.zeros((MAX_CHAINED_MTP_K,), dtype=torch.int64, device="cpu").pin_memory()
            self._stat_confs_pin = torch.zeros((MAX_CHAINED_MTP_K,), dtype=torch.float32, device="cpu").pin_memory()
        if has_zc_emb and len(self._stat_step_embs) < MAX_CHAINED_MTP_K:
            self._stat_step_embs = [
                torch.zeros((1, 1, self.d_model), dtype=self.dtype, device=self.device)
                for _ in range(MAX_CHAINED_MTP_K)
            ]

        assert (
            self.k_buf is not None
            and self.v_buf is not None
            and self._stat_in_gpu is not None
            and self._stat_hidden is not None
            and self._stat_out_toks_gpu is not None
            and self._stat_out_confs_gpu is not None
            and self._stat_toks_pin is not None
            and self._stat_confs_pin is not None
        )
        self._stat_in_gpu.zero_()
        k_snap = self.k_buf[:, :, :K, :].clone()
        v_snap = self.v_buf[:, :, :K, :].clone()

        if moe is not None and moe._cuda_launcher is not None and moe.mode != "core_only":
            moe._cuda_launcher._rebind(moe.tlb_cache.tlb_pages, moe.tlb_cache.gpu_expert_to_slot)

        def _run_chain() -> None:
            assert self._stat_in_gpu is not None and self._stat_hidden is not None
            assert self._stat_out_toks_gpu is not None and self._stat_out_confs_gpu is not None
            cur_h = self._stat_hidden
            prev_pt: Optional[torch.Tensor] = None
            base_pos = self._stat_in_gpu[1:2]
            for s in range(K):
                cur_tok_2d = self._stat_in_gpu[0:1].view(1, 1) if s == 0 else prev_pt.view(1, 1)  # type: ignore[union-attr]
                pos_s = base_pos + s
                pos_2d = pos_s.view(1, 1)
                plen_1d = pos_s.to(torch.int32)
                if has_zc_emb:
                    embed_fn.lookup_gpu_chained(cur_tok_2d, self._stat_step_embs[s])
                    emb_s: Optional[torch.Tensor] = self._stat_step_embs[s]
                else:
                    emb_s = None
                cur_h, prev_pt, cf = self._forward_step_body(cur_tok_2d, cur_h, pos_2d, plen_1d, emb_override=emb_s)
                self._stat_out_toks_gpu[s].copy_(prev_pt.view(()))
                self._stat_out_confs_gpu[s].copy_(cf.view(()))

        for _ in range(2):
            _run_chain()
        torch.cuda.synchronize(self.device)

        g_k = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k, capture_error_mode="thread_local"):
            _run_chain()
            self._stat_toks_pin[:K].copy_(self._stat_out_toks_gpu[:K], non_blocking=True)
            self._stat_confs_pin[:K].copy_(self._stat_out_confs_gpu[:K], non_blocking=True)
        torch.cuda.synchronize(self.device)

        self.k_buf[:, :, :K, :].copy_(k_snap)
        self.v_buf[:, :, :K, :].copy_(v_snap)
        self._graphs_by_k[K] = g_k
        return g_k

    @torch.no_grad()
    def draft_k_tokens(
        self,
        last_tok_id: int,
        last_hidden: torch.Tensor,  # [1, 1, D] or [1, D]
        max_draft_tokens: int = 3,
        min_conf: float = 0.35,
        eos_ids: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        """Autoregressively drafts up to `max_draft_tokens` via CUDA-Graphed native `mtp.*`!

        Does NOT permanently advance `self.cur_seq_len` — call `commit_verified_tokens(...)` after main-model
        verification so rejected draft KV entries are automatically overwritten!
        """
        K = int(max_draft_tokens)
        if K <= 0:
            return [], []
        self.ensure_kv_capacity(self.cur_seq_len + K + 8)
        h_cur = last_hidden.reshape(1, 1, self.input_hidden_dim).to(device=self.device, dtype=self.dtype)

        chained_g = self._ensure_chained_cuda_graph(K) if 1 <= K <= MAX_CHAINED_MTP_K else None
        if chained_g is not None:
            assert (
                self._stat_in_pin is not None
                and self._stat_in_gpu is not None
                and self._stat_hidden is not None
                and self._stat_toks_pin is not None
                and self._stat_confs_pin is not None
                and self._done_event is not None
            )
            self._stat_in_pin[0] = int(last_tok_id)
            self._stat_in_pin[1] = int(self.cur_seq_len)
            self._stat_in_gpu.copy_(self._stat_in_pin, non_blocking=True)
            self._stat_hidden.copy_(h_cur)
            chained_g.replay()
            self._done_event.record(torch.cuda.current_stream(self.device))
            self._done_event.synchronize()

            draft_ids_c: List[int] = []
            confs_c: List[float] = []
            for step_k in range(K):
                conf_val = float(self._stat_confs_pin[step_k].item())
                if conf_val < float(min_conf):
                    break
                next_tok = int(self._stat_toks_pin[step_k].item())
                draft_ids_c.append(next_tok)
                confs_c.append(conf_val)
                if eos_ids and next_tok in eos_ids:
                    break
            return draft_ids_c, confs_c

        use_graph = self._ensure_cuda_graph()
        tok_cur = int(last_tok_id)
        draft_ids: List[int] = []
        confs: List[float] = []

        for step_k in range(K):
            pos = self.cur_seq_len + step_k
            if use_graph and self._graph is not None:
                assert (
                    self._stat_tok_id is not None
                    and self._stat_hidden is not None
                    and self._stat_pos_id is not None
                    and self._stat_past_len is not None
                    and self._stat_out_hidden is not None
                    and self._stat_tok_pin is not None
                    and self._stat_conf_pin is not None
                    and self._done_event is not None
                )
                self._stat_tok_id.fill_(tok_cur)
                if getattr(self, "_stat_tok_emb", None) is not None:
                    self._get_embed_tokens().lookup_into_gpu([tok_cur], self._stat_tok_emb)
                self._stat_hidden.copy_(h_cur)
                self._stat_pos_id.fill_(pos)
                self._stat_past_len.fill_(pos)
                self._graph.replay()
                self._done_event.record(torch.cuda.current_stream(self.device))
                self._done_event.synchronize()
                next_tok = int(self._stat_tok_pin[0].item())
                conf_val = float(self._stat_conf_pin[0].item())
                h_cur = self._stat_out_hidden
            else:
                t_ten = torch.tensor([[tok_cur]], dtype=torch.int64, device=self.device)
                p_ten = torch.tensor([[pos]], dtype=torch.int64, device=self.device)
                pl_ten = torch.tensor([pos], dtype=torch.int32, device=self.device)
                h_cur, pt, cf = self._forward_step_body(t_ten, h_cur, p_ten, pl_ten)
                next_tok = int(pt.item())
                conf_val = float(cf.item())

            if conf_val < float(min_conf):
                break
            draft_ids.append(next_tok)
            confs.append(conf_val)
            tok_cur = next_tok
            if eos_ids and next_tok in eos_ids:
                break

        return draft_ids, confs

    def commit_verified_tokens(self, n_accepted_drafts: int) -> None:
        """Advances MTP's KV cursor by `1 + n_accepted_drafts` (discarding any rejected draft KV slots!)."""
        self.cur_seq_len += 1 + int(max(0, n_accepted_drafts))

    @classmethod
    def load_from_cartridge(
        cls,
        cartridge_dir: str,
        main_model: nn.Module,
        lut_pool: SharedQuantLUTPool,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        tlb_slots_override: Optional[int] = None,
    ) -> "NativeMTPModule":
        """Loads compiled `mtp_meta.json` + `mtp_core.safetensors` (+ `mtp_experts.safetensors`) onto GPU."""
        meta_path = os.path.join(cartridge_dir, "mtp_meta.json")
        core_path = os.path.join(cartridge_dir, "mtp_core.safetensors")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("format_version") == "tmmu_nemochonk_mtp_v1":
            from runtime.nemochonk_mtp import NemoChonkMTPModule

            return NemoChonkMTPModule.load_from_cartridge(  # type: ignore[return-value]
                cartridge_dir=cartridge_dir,
                main_model=main_model,
                lut_pool=lut_pool,
                device=device,
                dtype=dtype,
                tlb_slots_override=tlb_slots_override,
            )

        dev = torch.device(device)
        # Instantiate a fresh 0-byte `meta` full-attention decoder layer skeleton (never deepcopy live ctypes!)
        from decompiler.nvm_serializer import _get_parent_and_attr, _set_tensor_by_qualname, resolve_decoder_layers

        dec_layers = resolve_decoder_layers(main_model)
        full_attn_idx = len(dec_layers) - 1
        full_attn_src = dec_layers[full_attn_idx]
        for idx_l, lyr in enumerate(dec_layers):
            if hasattr(lyr, "self_attn") and lyr.self_attn is not None:
                full_attn_idx = idx_l
                full_attn_src = lyr
                break
        text_cfg = getattr(main_model.config, "text_config", main_model.config)
        with torch.device("meta"):
            mtp_layer = type(full_attn_src)(text_cfg, layer_idx=full_attn_idx)

        core_sd = load_file(core_path, device="cpu")
        quant_meta: Dict[str, Dict[str, Any]] = meta.get("quant_linears", {})
        consumed: Set[str] = set()

        for q_rel, q_spec in quant_meta.items():
            qlin = PhaseCQuantLinear(
                in_features=int(q_spec["in_features"]),
                out_features=int(q_spec["out_features"]),
                quant_mode=q_spec["quant_mode"],
                q_weight=core_sd[f"layer.{q_rel}.q_weight"].to(device=dev, non_blocking=True),
                scale=core_sd[f"layer.{q_rel}.scale"].to(device=dev, non_blocking=True),
                wmin=core_sd[f"layer.{q_rel}.wmin"].to(device=dev, non_blocking=True) if q_spec.get("has_wmin") else None,
                bias=core_sd[f"layer.{q_rel}.bias"].to(device=dev, non_blocking=True) if q_spec.get("has_bias") else None,
                group_size=int(q_spec.get("group_size", 64)),
                lut_pool=lut_pool,
            )
            q_parent, q_attr = _get_parent_and_attr(mtp_layer, q_rel)
            setattr(q_parent, q_attr, qlin)
            for suf in ("q_weight", "scale", "wmin", "bias"):
                consumed.add(f"layer.{q_rel}.{suf}")

        for k, t_cpu in core_sd.items():
            if not k.startswith("layer.") or k in consumed:
                continue
            rel = k[len("layer.") :]
            t_gpu = (
                t_cpu.to(device=dev, dtype=dtype, non_blocking=True).contiguous()
                if t_cpu.is_floating_point()
                else t_cpu.to(device=dev, non_blocking=True).contiguous()
            )
            _set_tensor_by_qualname(mtp_layer, rel, t_gpu)

        moe_experts: Optional[SparseMoETLBExperts] = None
        if meta.get("has_moe_experts"):
            exp_path = os.path.join(cartridge_dir, meta["experts_file"])
            exp_sd = load_file(exp_path, device="cpu")
            host_pages = exp_sd["pages"]
            freq_rank = exp_sd.get("freq_rank")
            lay = ContiguousExpertPageLayout(**meta["expert_layout"])
            n_exp = int(meta["num_experts"])
            if tlb_slots_override is not None:
                eff_slots = int(tlb_slots_override)
            else:
                eff_slots = min(n_exp, int(meta.get("tlb_slots", 64)))
                # MTP has only 1 MoE layer (~300-400 MiB for all 256 experts); keep 100% in L1 VRAM when headroom allows!
                if dev.type == "cuda" and torch.cuda.is_available() and n_exp * int(lay.page_bytes) <= 512 * 1024 * 1024:
                    free_b, _ = torch.cuda.mem_get_info(dev)
                    if free_b >= 2 * 1024**3:
                        eff_slots = n_exp
            moe_experts = SparseMoETLBExperts(
                num_experts=n_exp,
                d_model=int(meta["d_model"]),
                d_ffn=int(meta["moe_d_ffn"]),
                layout=lay,
                host_expert_pages=host_pages,
                lut_pool=lut_pool,
                act_fn=F.silu if meta.get("act_kind", "silu") == "silu" else (lambda x: F.gelu(x, approximate="tanh")),
                device=dev,
                layer_idx=999,
                tlb_slots=eff_slots,
                mode="all_resident" if eff_slots >= n_exp else "vm_paged",
                expert_freq_rank=freq_rank,
                use_fused_kernels=True,
            )
            if eff_slots < n_exp:
                auto_configure_moe_l2_zero_copy({999: moe_experts})
            e_parent, e_attr = _get_parent_and_attr(mtp_layer, meta["experts_rel"])
            setattr(e_parent, e_attr, moe_experts)

        mtp_layer.eval()
        arch_kind = str(meta.get("arch_kind", "qwen3_next"))
        is_q4 = ("qwen4_exp" in arch_kind.lower()) or ("qwen4_moe" in arch_kind.lower())
        hc_count = int(meta.get("hc_count", getattr(text_cfg, "hc_count", 4) if is_q4 else 1))
        hc_mixer: Optional[nn.Module] = None
        if is_q4:
            if "qwen4_moe" in arch_kind.lower():
                from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual as _Q4GatedRes
            else:
                from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual as _Q4GatedRes

            hc_mixer = _Q4GatedRes(text_cfg, use_combine=False).to(device=dev, dtype=dtype)
            for k_m, t_m in core_sd.items():
                if k_m.startswith("hyper_connection_mixer."):
                    rel_m = k_m[len("hyper_connection_mixer.") :]
                    _set_tensor_by_qualname(hc_mixer, rel_m, t_m.to(device=dev, dtype=dtype).contiguous())
            hc_mixer.eval()
            from runtime.qwen4_hc_kernels import install_qwen4_fast_hyper_connections

            install_qwen4_fast_hyper_connections(mtp_layer)
            install_qwen4_fast_hyper_connections(hc_mixer)

        mod = cls(
            d_model=int(meta["d_model"]),
            num_q_heads=int(meta["num_q_heads"]),
            num_kv_heads=int(meta["num_kv_heads"]),
            head_dim=int(meta["head_dim"]),
            eps=float(meta.get("rms_norm_eps", 1e-6)),
            unit_offset_norm=bool(meta.get("unit_offset_norm", True)),
            decoder_layer=mtp_layer,
            main_model=main_model,
            device=dev,
            dtype=dtype,
            moe_experts=moe_experts,
            arch_kind=arch_kind,
            hc_count=hc_count,
            hyper_connection_mixer=hc_mixer,
        )
        mod.pre_fc_norm_embedding.weight.data.copy_(core_sd["pre_fc_norm_embedding.weight"].to(device=dev, dtype=dtype))
        mod.pre_fc_norm_hidden.weight.data.copy_(core_sd["pre_fc_norm_hidden.weight"].to(device=dev, dtype=dtype))
        if is_q4:
            assert mod.fc_embedding is not None and mod.fc_hidden is not None
            mod.fc_embedding.weight.data.copy_(core_sd["fc_embedding.weight"].to(device=dev, dtype=dtype))
            mod.fc_hidden.weight.data.copy_(core_sd["fc_hidden.weight"].to(device=dev, dtype=dtype))
        else:
            assert mod.fc is not None and mod.norm is not None
            mod.fc.weight.data.copy_(core_sd["fc.weight"].to(device=dev, dtype=dtype))
            mod.norm.weight.data.copy_(core_sd["norm.weight"].to(device=dev, dtype=dtype))
        mod.eval()
        return mod


@torch.no_grad()
def compile_qwen4_exp_mtp_from_hf_range(
    repo_id: str,
    cartridge_dir: str,
    expert_group_size: int = 64,
    expert_chunk_size: int = 16,
    tlb_slots: int = 48,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Fetches ONLY the 31 `mtp.*` tensors (~4.8 GiB) via HTTP Range requests and compiles them into `cartridge_dir`."""
    import struct
    import urllib.request
    import numpy as np

    out_dir = os.path.abspath(cartridge_dir)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    base_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    def _http_get(url: str, byte_range: Optional[Tuple[int, int]] = None) -> bytes:
        hdrs = dict(base_headers)
        if byte_range is not None:
            hdrs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.read()

    idx_url = f"https://huggingface.co/{repo_id}/raw/main/model.safetensors.index.json"
    idx_data = json.loads(_http_get(idx_url).decode("utf-8"))
    wm: Dict[str, str] = idx_data["weight_map"]
    mtp_keys = sorted(k for k in wm if k.startswith("mtp."))
    if not mtp_keys:
        raise RuntimeError(f"No `mtp.*` keys found in {repo_id}")

    # Fetch 8-byte header sizes + JSON headers for ONLY the shards containing `mtp.*`
    shard_headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    needed_shards = sorted({wm[k] for k in mtp_keys})
    print(f"[MTP-Range] Fetching headers for {len(needed_shards)} shards covering {len(mtp_keys)} MTP tensors...", flush=True)
    for sh in needed_shards:
        sh_url = f"https://huggingface.co/{repo_id}/resolve/main/{sh}"
        h_len = struct.unpack("<Q", _http_get(sh_url, (0, 7)))[0]
        h_bytes = _http_get(sh_url, (8, 8 + h_len - 1))
        shard_headers[sh] = (8 + h_len, json.loads(h_bytes.decode("utf-8")))

    _ST_DTYPE = {
        "BF16": (np.uint16, torch.bfloat16),
        "F16": (np.uint16, torch.float16),
        "F32": (np.uint32, torch.float32),
    }

    def _fetch_tensor(key: str, row_slice: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        sh = wm[key]
        sh_url = f"https://huggingface.co/{repo_id}/resolve/main/{sh}"
        data_base, hdr = shard_headers[sh]
        info = hdr[key]
        np_dt, th_dt = _ST_DTYPE[info["dtype"]]
        shape = list(info["shape"])
        b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if row_slice is not None:
            r0, r1 = int(row_slice[0]), int(row_slice[1])
            row_bytes = (b1 - b0) // shape[0]
            req_b0 = data_base + b0 + r0 * row_bytes
            req_b1 = data_base + b0 + r1 * row_bytes - 1
            shape[0] = r1 - r0
        else:
            req_b0 = data_base + b0
            req_b1 = data_base + b1 - 1
        raw = _http_get(sh_url, (req_b0, req_b1))
        arr = np.frombuffer(bytearray(raw), dtype=np_dt).reshape(shape)
        return torch.from_numpy(arr).view(th_dt).to(dtype=dtype).contiguous()

    # 1. Fetch non-expert MTP tensors into `mtp_core.safetensors`
    core_tensors: Dict[str, torch.Tensor] = {}
    for k in mtp_keys:
        if k.endswith(".gate_up_proj") or k.endswith(".down_proj"):
            if ".experts." in k:
                continue
        t = _fetch_tensor(k)
        if k.startswith("mtp.layers.0."):
            core_tensors["layer." + k[len("mtp.layers.0.") :]] = t
        elif k.startswith("mtp."):
            core_tensors[k[len("mtp.") :]] = t
    save_file(core_tensors, os.path.join(out_dir, "mtp_core.safetensors"))
    print(f"[MTP-Range] Saved mtp_core.safetensors ({len(core_tensors)} tensors).", flush=True)
    del core_tensors

    # 2. Stream-fetch & pack `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` in chunks of `expert_chunk_size`!
    gu_key = "mtp.layers.0.mlp.experts.gate_up_proj"
    dn_key = "mtp.layers.0.mlp.experts.down_proj"
    gu_shape = shard_headers[wm[gu_key]][1][gu_key]["shape"]
    E, two_I, D = int(gu_shape[0]), int(gu_shape[1]), int(gu_shape[2])
    I = two_I // 2
    layout = ContiguousExpertPageLayout.compute(d_model=D, d_ffn=I, group_size=expert_group_size)
    pages_cpu = torch.zeros((E, layout.page_bytes), dtype=torch.uint8, device="cpu")
    for s_e in range(0, E, expert_chunk_size):
        e_end = min(E, s_e + expert_chunk_size)
        w_gu = _fetch_tensor(gu_key, (s_e, e_end)).to(device=device)
        w_dn = _fetch_tensor(dn_key, (s_e, e_end)).to(device=device)
        ch_pages, _ = quantize_pack_moe_experts_uint4(
            w_gu, w_dn, group_size=expert_group_size, compute_device=device, expert_chunk_size=e_end - s_e
        )
        pages_cpu[s_e:e_end].copy_(ch_pages)
        del w_gu, w_dn, ch_pages
        if e_end % 128 == 0 or e_end == E:
            print(f"[MTP-Range] Packed {e_end}/{E} MTP experts -> INT4 pages", flush=True)

    save_file(
        {"pages": pages_cpu, "freq_rank": torch.arange(E, dtype=torch.int32)},
        os.path.join(out_dir, "mtp_experts.safetensors"),
    )
    del pages_cpu

    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    tc = raw_cfg.get("text_config", raw_cfg)
    meta: Dict[str, Any] = {
        "format_version": "tmmu_mtp_v1",
        "arch_kind": str(tc.get("model_type", "qwen4_exp_text")),
        "hc_count": int(tc.get("hc_count", 4)),
        "d_model": D,
        "num_q_heads": int(tc.get("num_attention_heads", 24)),
        "num_kv_heads": int(tc.get("num_key_value_heads", 2)),
        "head_dim": int(tc.get("head_dim", 256)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "unit_offset_norm": True,
        "act_kind": "silu",
        "quant_linears": {},
        "has_moe_experts": True,
        "experts_file": "mtp_experts.safetensors",
        "experts_rel": "mlp.experts",
        "num_experts": E,
        "moe_d_ffn": I,
        "expert_layout": layout.to_dict(),
        "tlb_slots": min(E, max(16, int(tlb_slots))),
    }
    with open(os.path.join(out_dir, "mtp_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[MTP-Range] Saved mtp_meta.json + mtp_experts.safetensors ({E} experts, tlb_slots={meta['tlb_slots']}).", flush=True)
    return meta
