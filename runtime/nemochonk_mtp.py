"""Native 3-Token Multi-Token Prediction (MTP) Speculative Drafter for Mistral 5 / NemoChonk.

Implements:
  1. `fetch_and_compile_nemochonk_mtp_via_range`: Stream-downloads ONLY the 2,081 MTP tensors
     (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`) from `mistralai/NemoChonk-Nano-95B-A7B-Preview`
     via coalesced HTTP Range requests (~1.8 GiB instead of 63 GiB!), dequantizes the 512 MXFP4
     routed experts on GPU, and saves `mtp_core.safetensors`, `mtp_experts.safetensors`, and
     `mtp_meta.json` directly into an existing `.tmmu` cartridge (zero main-cartridge recompile!).
  2. `NemoChonkMTPModule`: Duck-typed drop-in for `NativeMTPModule` supporting chained 3-token
     speculative drafting, confidence-gated early stop, CPU Radix-cache KV snapshots, and exact
     `commit_verified_tokens(n_accepted)` KV pointer rollback.
"""

from __future__ import annotations

import json
import os
import struct
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from runtime.gpu_page_tlb import SharedQuantLUTPool
from runtime.moe_expert_tlb import (
    SparseMoETLBExperts,
    auto_configure_moe_l2_zero_copy,
    quantize_pack_moe_experts_uint4,
)
from runtime.moe_tlb_kernels import ContiguousExpertPageLayout
from runtime.nemochonk_kernels import NemoChonkClampedRelu2, dequantize_mxfp4_gpu

DEFAULT_NEMOCHONK_MTP_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
NEMOCHONK_MTP_FORMAT_VERSION = "tmmu_nemochonk_mtp_v1"


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    return out.to(x.dtype)


def _clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return F.relu(c).pow(2).to(x.dtype)


class NemoChonkMTPModule(nn.Module):
    """Runtime 1-layer Latent-Shortcut-MoE + NoPE Sparse-MQA MTP drafter for NemoChonk."""

    def __init__(
        self,
        core_sd: Dict[str, torch.Tensor],
        moe_experts: SparseMoETLBExperts,
        main_model: nn.Module,
        meta: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.meta = dict(meta)
        self.is_qwen4_exp = False
        self.d_model = int(meta.get("d_model", 3072))
        self.num_q_heads = int(meta.get("num_q_heads", 16))
        self.num_kv_heads = int(meta.get("num_kv_heads", 1))
        self.head_dim = int(meta.get("head_dim", 256))
        self.attn_scale = self.head_dim ** -0.5
        self.rms_norm_eps = float(meta.get("rms_norm_eps", 1e-5))
        self.dsa_topk = int(meta.get("dsa_topk", 2048))
        self.dsa_n_heads = int(meta.get("dsa_n_heads", 4))
        self.dsa_head_dim = int(meta.get("dsa_head_dim", 128))
        self.dsa_norm_eps = float(meta.get("dsa_norm_eps", 1e-6))
        self.dsa_weight_scale = (self.dsa_head_dim * self.dsa_n_heads) ** -0.5
        self.top_k = int(meta.get("top_k", 10))
        self.routed_scale = float(meta.get("routed_scale", 3.16))
        self.expert_latent_dim = int(meta.get("expert_latent_dim", 768))
        self.clamp_scale = float(meta.get("clamp_scale", 16.0))
        self.concat_order = str(meta.get("concat_order", "eh"))

        self._main_model_ref = [main_model]
        self._moe_experts = moe_experts

        def _reg(name: str, key: str, keep_f32: bool = False) -> None:
            t = core_sd[key]
            td = torch.float32 if keep_f32 else dtype
            self.register_buffer(name, t.to(device=device, dtype=td).contiguous(), persistent=False)

        _reg("mtp_norm_e", "mtp_norm_e.weight")
        _reg("mtp_norm_h", "mtp_norm_h.weight")
        _reg("mtp_linear_w", "mtp_linear.weight")
        _reg("mtp_norm", "mtp_norm.weight")

        _reg("attn_norm", "mtp_layers.0.attention_norm.weight")
        _reg("wq", "mtp_layers.0.attention.wq.weight")
        _reg("wk", "mtp_layers.0.attention.wk.weight")
        _reg("wv", "mtp_layers.0.attention.wv.weight")
        _reg("wo", "mtp_layers.0.attention.wo.weight")

        _reg("idx_q_norm_w", "mtp_layers.0.attention.indexer.q_input_norm.weight")
        _reg("idx_q_norm_b", "mtp_layers.0.attention.indexer.q_input_norm.bias")
        _reg("idx_wq_b", "mtp_layers.0.attention.indexer.wq_b.weight")
        _reg("idx_wk", "mtp_layers.0.attention.indexer.wk.weight")
        _reg("idx_k_norm_w", "mtp_layers.0.attention.indexer.k_norm.weight")
        _reg("idx_k_norm_b", "mtp_layers.0.attention.indexer.k_norm.bias")
        _reg("idx_w_proj", "mtp_layers.0.attention.indexer.weights_proj.weight")

        _reg("ffn_norm", "mtp_layers.0.ffn_norm.weight")
        _reg("sc_pre_norm", "mtp_layers.0.shortcut_moe_pre_norm.weight")
        _reg("gate_w", "mtp_layers.0.gate.weight")
        _reg("router_biases", "mtp_layers.0.router_biases", keep_f32=True)
        _reg("down_proj_w", "mtp_layers.0.routed_expert_down_proj.weight")
        _reg("routed_norm_w", "mtp_layers.0.routed_expert_norm.weight")
        _reg("up_proj_w", "mtp_layers.0.routed_expert_up_proj.weight")
        _reg("shared_w1", "mtp_layers.0.shared_experts.w1.weight")
        _reg("shared_w2", "mtp_layers.0.shared_experts.w2.weight")

        # Compact 1-layer MQA KV cache + indexer K cache
        self.kv_cap: int = 0
        self.kv_len: int = 0
        self._committed_kv_len: int = 0
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.idx_k_cache: Optional[torch.Tensor] = None

    @property
    def moe_experts(self) -> Optional[SparseMoETLBExperts]:
        return self._moe_experts

    def _get_embed_tokens(self) -> nn.Module:
        m = self._main_model_ref[0]
        if hasattr(m, "model") and hasattr(m.model, "language_model"):
            return m.model.language_model.embed_tokens
        return m.get_input_embeddings()

    def _get_lm_head(self) -> nn.Module:
        return self._main_model_ref[0].lm_head

    def release(self) -> None:
        self.k_cache = None
        self.v_cache = None
        self.idx_k_cache = None
        self.kv_cap = 0
        self.kv_len = 0
        self._committed_kv_len = 0
        if self._moe_experts is not None:
            self._moe_experts.release_tlb()

    def ensure_kv_capacity(self, needed_seq_len: int) -> None:
        need = max(256, int(needed_seq_len) + 64)
        if self.kv_cap >= need and self.k_cache is not None:
            return
        new_cap = max(need, self.kv_cap * 2 if self.kv_cap > 0 else 2048)
        new_k = torch.empty((1, self.num_kv_heads, new_cap, self.head_dim), dtype=self.dtype, device=self.device)
        new_v = torch.empty((1, self.num_kv_heads, new_cap, self.head_dim), dtype=self.dtype, device=self.device)
        new_ik = torch.empty((1, new_cap, self.dsa_head_dim), dtype=self.dtype, device=self.device)
        if self.k_cache is not None and self.kv_len > 0:
            n_copy = min(self.kv_len, new_cap)
            new_k[:, :, :n_copy, :].copy_(self.k_cache[:, :, :n_copy, :])
            new_v[:, :, :n_copy, :].copy_(self.v_cache[:, :, :n_copy, :])
            new_ik[:, :n_copy, :].copy_(self.idx_k_cache[:, :n_copy, :])
        self.k_cache = new_k
        self.v_cache = new_v
        self.idx_k_cache = new_ik
        self.kv_cap = new_cap

    def _fuse_input(self, tok_ids: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        emb = self._get_embed_tokens()(tok_ids).to(device=self.device, dtype=self.dtype)
        e_n = _rmsnorm(emb, self.mtp_norm_e, self.rms_norm_eps)
        h_n = _rmsnorm(prev_hidden.to(device=self.device, dtype=self.dtype), self.mtp_norm_h, self.rms_norm_eps)
        cat = torch.cat([e_n, h_n], dim=-1) if self.concat_order == "eh" else torch.cat([h_n, e_n], dim=-1)
        return F.linear(cat, self.mtp_linear_w)

    @torch.no_grad()
    def _forward_block(self, x_pre: torch.Tensor, start_pos: int) -> torch.Tensor:
        bsz, seq_len, _ = x_pre.shape
        self.ensure_kv_capacity(start_pos + seq_len)
        assert self.k_cache is not None and self.v_cache is not None and self.idx_k_cache is not None

        # 1. NoPE Sparse MQA + DSA Indexer
        x_a = _rmsnorm(x_pre, self.attn_norm, self.rms_norm_eps)
        q = F.linear(x_a, self.wq).view(bsz, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = F.linear(x_a, self.wk).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x_a, self.wv).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_idx = F.layer_norm(
            F.linear(x_a, self.idx_wk).float(),
            (self.dsa_head_dim,),
            self.idx_k_norm_w.float(),
            self.idx_k_norm_b.float(),
            self.dsa_norm_eps,
        ).to(self.dtype)

        end_pos = start_pos + seq_len
        self.k_cache[:, :, start_pos:end_pos, :].copy_(k)
        self.v_cache[:, :, start_pos:end_pos, :].copy_(v)
        self.idx_k_cache[:, start_pos:end_pos, :].copy_(k_idx)

        k_all = self.k_cache[:, :, :end_pos, :]
        v_all = self.v_cache[:, :, :end_pos, :]
        k_exp = k_all.expand(-1, self.num_q_heads, -1, -1)
        v_exp = v_all.expand(-1, self.num_q_heads, -1, -1)

        if end_pos > self.dsa_topk:
            q_pos = torch.arange(start_pos, end_pos, device=self.device)[:, None]
            k_pos = torch.arange(end_pos, device=self.device)[None, :]
            allowed = (k_pos <= q_pos).unsqueeze(0).expand(bsz, -1, -1)
            q_in = F.layer_norm(
                x_a.float(), (self.d_model,), self.idx_q_norm_w.float(), self.idx_q_norm_b.float(), self.dsa_norm_eps
            ).to(self.dtype)
            q_idx = F.linear(q_in, self.idx_wq_b).view(bsz, seq_len, self.dsa_n_heads, self.dsa_head_dim).float()
            w_idx = F.linear(x_a, self.idx_w_proj).float() * self.dsa_weight_scale
            dot = torch.einsum("bthd,bsd->bths", q_idx, self.idx_k_cache[:, :end_pos, :].float())
            scores = (F.relu(dot) * w_idx.unsqueeze(-1)).sum(dim=2).masked_fill(~allowed, float("-inf"))
            topk_i = torch.topk(scores, k=self.dsa_topk, dim=-1).indices
            sp_mask = torch.zeros_like(allowed).scatter_(-1, topk_i, True) & allowed
            attn_bias = torch.zeros((bsz, 1, seq_len, end_pos), dtype=q.dtype, device=self.device)
            attn_bias.masked_fill_(~sp_mask.unsqueeze(1), torch.finfo(q.dtype).min)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, scale=self.attn_scale)
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=self.attn_scale)
        elif start_pos == 0:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.attn_scale)
        else:
            q_pos = torch.arange(start_pos, end_pos, device=self.device)[:, None]
            k_pos = torch.arange(end_pos, device=self.device)[None, :]
            attn_bias = torch.zeros((bsz, 1, seq_len, end_pos), dtype=q.dtype, device=self.device)
            attn_bias.masked_fill_((k_pos > q_pos)[None, None, :, :], torch.finfo(q.dtype).min)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, scale=self.attn_scale)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_q_heads * self.head_dim)
        x_mid = x_pre + F.linear(attn_out, self.wo)

        # 2. Latent Shortcut MoE (routed branch reads x_pre; shared branch reads x_mid)
        x_sc = _rmsnorm(x_pre, self.sc_pre_norm, self.rms_norm_eps)
        r_logits = F.linear(x_sc.float(), self.gate_w.float())
        r_scores = torch.sigmoid(r_logits)
        sel = r_scores + self.router_biases
        topk_idx = torch.topk(sel, k=self.top_k, dim=-1).indices
        topk_w = torch.gather(r_scores, dim=-1, index=topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * self.routed_scale

        z_in = F.linear(x_sc, self.down_proj_w).reshape(-1, self.expert_latent_dim)
        z_out = self._moe_experts(z_in, topk_idx.reshape(-1, self.top_k), topk_w.reshape(-1, self.top_k))
        z_out = _rmsnorm(z_out.to(self.dtype).view(bsz, seq_len, self.expert_latent_dim), self.routed_norm_w, self.rms_norm_eps)
        u_routed = F.linear(z_out, self.up_proj_w)

        x_sh = _rmsnorm(x_mid, self.ffn_norm, self.rms_norm_eps)
        u_shared = F.linear(_clamped_relu2(F.linear(x_sh, self.shared_w1), self.clamp_scale), self.shared_w2)

        return _rmsnorm(x_mid + u_routed + u_shared, self.mtp_norm, self.rms_norm_eps)

    @torch.no_grad()
    def prepare_streaming_prefill(
        self,
        total_prompt_len: int,
        start_offset: int = 0,
        kv_cpu_snap: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> None:
        self.ensure_kv_capacity(max(256, int(total_prompt_len) + 256))
        self.kv_len = 0
        self._committed_kv_len = 0
        want_n = max(0, int(start_offset) - 1) if int(start_offset) > 0 else 0
        if kv_cpu_snap is not None and len(kv_cpu_snap) >= 2 and self.k_cache is not None and self.v_cache is not None:
            k_c, v_c = kv_cpu_snap[0], kv_cpu_snap[1]
            n = min(int(k_c.shape[2]), want_n) if want_n > 0 else int(k_c.shape[2])
            if n > 0:
                self.k_cache[:, :, :n, :].copy_(k_c[:, :, :n, :].to(device=self.device, dtype=self.dtype))
                self.v_cache[:, :, :n, :].copy_(v_c[:, :, :n, :].to(device=self.device, dtype=self.dtype))
                if len(kv_cpu_snap) >= 3 and self.idx_k_cache is not None:
                    self.idx_k_cache[:, :n, :].copy_(kv_cpu_snap[2][:, :n, :].to(device=self.device, dtype=self.dtype))
                self.kv_len = n
                self._committed_kv_len = n

    @torch.no_grad()
    def append_streaming_prefill_chunk(
        self,
        full_input_ids: torch.Tensor,
        h_prev_last_gpu: Optional[torch.Tensor],
        h_chunk_gpu: torch.Tensor,
        p_start: int,
        p_end: int,
    ) -> None:
        ps, pe = int(p_start), int(p_end)
        if pe <= ps:
            return
        if ps == 0:
            if pe <= 1:
                return
            next_tok_ids = full_input_ids[:, 1:pe]
            prev_hidden = h_chunk_gpu[:, :-1, :]
        else:
            next_tok_ids = full_input_ids[:, ps:pe]
            if pe - ps == 1:
                assert h_prev_last_gpu is not None
                prev_hidden = h_prev_last_gpu
            else:
                assert h_prev_last_gpu is not None
                prev_hidden = torch.cat([h_prev_last_gpu, h_chunk_gpu[:, :-1, :]], dim=1)
        n_toks = int(next_tok_ids.shape[1])
        if n_toks <= 0:
            return
        x_pre = self._fuse_input(next_tok_ids, prev_hidden)
        _ = self._forward_block(x_pre, start_pos=self.kv_len)
        self.kv_len += n_toks
        self._committed_kv_len = self.kv_len

    @torch.no_grad()
    def prefill_from_hidden(self, input_ids: torch.Tensor, hidden_states: torch.Tensor) -> None:
        seq_len = int(input_ids.shape[1])
        self.prepare_streaming_prefill(seq_len, start_offset=0, kv_cpu_snap=None)
        if seq_len <= 1:
            return
        self.append_streaming_prefill_chunk(input_ids, None, hidden_states, 0, seq_len)

    def snapshot_kv_cpu(self, upto_entries: Optional[int] = None) -> Optional[Tuple[torch.Tensor, ...]]:
        if self.k_cache is None or self.v_cache is None or self.idx_k_cache is None:
            return None
        n = self._committed_kv_len if upto_entries is None else min(int(upto_entries), self._committed_kv_len)
        if n <= 0:
            return None
        return (
            self.k_cache[:, :, :n, :].detach().cpu().contiguous(),
            self.v_cache[:, :, :n, :].detach().cpu().contiguous(),
            self.idx_k_cache[:, :n, :].detach().cpu().contiguous(),
        )

    @torch.no_grad()
    def draft_k_tokens(
        self,
        last_tok_id: int,
        last_hidden: torch.Tensor,
        max_draft_tokens: int = 3,
        min_conf: float = 0.35,
        eos_ids: Optional[Any] = None,
    ) -> Tuple[List[int], List[float]]:
        k_req = max(0, min(int(max_draft_tokens), 6))
        if k_req == 0:
            return [], []
        self.kv_len = self._committed_kv_len
        lm_head = self._get_lm_head()
        drafts: List[int] = []
        confs: List[float] = []
        cur_tok = int(last_tok_id)
        cur_h = last_hidden.to(device=self.device, dtype=self.dtype)
        if cur_h.ndim == 2:
            cur_h = cur_h.unsqueeze(1)

        for step_i in range(k_req):
            tok_t = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
            x_pre = self._fuse_input(tok_t, cur_h)
            h_next = self._forward_block(x_pre, start_pos=self.kv_len)
            self.kv_len += 1
            if hasattr(lm_head, "weight"):
                logits = F.linear(h_next.float(), lm_head.weight.float())
            else:
                logits = lm_head(h_next).float()
            l_vec = logits[0, 0]
            top_val, top_id = torch.max(l_vec, dim=-1)
            lse = torch.logsumexp(l_vec, dim=-1)
            conf = float(torch.exp(top_val - lse).item())
            tid = int(top_id.item())
            if step_i > 0 and conf < float(min_conf):
                self.kv_len -= 1
                break
            drafts.append(tid)
            confs.append(conf)
            if eos_ids is not None and tid in eos_ids:
                break
            cur_tok = tid
            cur_h = h_next
        return drafts, confs

    def commit_verified_tokens(self, n_accepted_drafts: int) -> None:
        # Advance committed pointer by (1 verified base token + n_accepted_drafts)
        self._committed_kv_len = min(self.kv_len, self._committed_kv_len + 1 + max(0, int(n_accepted_drafts)))
        self.kv_len = self._committed_kv_len

    @classmethod
    def load_from_cartridge(
        cls,
        cartridge_dir: str,
        main_model: nn.Module,
        lut_pool: SharedQuantLUTPool,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        tlb_slots_override: Optional[int] = None,
    ) -> "NemoChonkMTPModule":
        meta_path = os.path.join(cartridge_dir, "mtp_meta.json")
        core_path = os.path.join(cartridge_dir, "mtp_core.safetensors")
        exp_path = os.path.join(cartridge_dir, "mtp_experts.safetensors")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        dev = torch.device(device)
        core_sd = load_file(core_path, device="cpu")
        exp_sd = load_file(exp_path, device="cpu")
        pages_cpu = exp_sd["pages"].contiguous()
        freq_rank = exp_sd.get("freq_rank")

        ld = meta["expert_layout"]
        layout = ContiguousExpertPageLayout(
            **{k: (bool(v) if k == "is_gated" else int(v)) for k, v in ld.items()}
        )
        E = int(meta.get("num_experts", pages_cpu.shape[0]))
        D = int(meta.get("expert_latent_dim", layout.d_model))
        I = int(meta.get("moe_d_ffn", layout.d_ffn))
        env_mtp_bits = os.environ.get("TMMU_MTP_L1_BITS", "").strip()
        if env_mtp_bits in ("2", "3", "4"):
            mtp_bits = int(env_mtp_bits)
        else:
            # Default MTP to 3-bit (`~1.34 GiB` all-resident or `~0.67 GiB` @ 256 slots) for high acceptance!
            mtp_bits = 3
        env_mtp_slots = os.environ.get("TMMU_MTP_TLB_SLOTS", "").strip()
        if tlb_slots_override is not None:
            eff_slots = min(E, max(16, int(tlb_slots_override)))
        elif env_mtp_slots:
            eff_slots = min(E, max(16, int(env_mtp_slots)))
        else:
            eff_slots = min(E, int(meta.get("tlb_slots", 256)))

        moe_vm = SparseMoETLBExperts(
            num_experts=E,
            d_model=D,
            d_ffn=I,
            layout=layout,
            host_expert_pages=pages_cpu,
            lut_pool=lut_pool,
            act_fn=NemoChonkClampedRelu2(float(meta.get("clamp_scale", 16.0))),
            device=dev,
            tlb_slots=eff_slots,
            expert_freq_rank=freq_rank,
            mode="all_resident" if eff_slots >= E else "vm_paged",
            tlb_strategy="exact_demand",
            layer_idx=0,
            use_fused_kernels=True,
            l1_bits=mtp_bits,
        )
        if eff_slots < E:
            auto_configure_moe_l2_zero_copy({0: moe_vm}, reserve_free_ram_gb=2.0)

        return cls(core_sd=core_sd, moe_experts=moe_vm, main_model=main_model, meta=meta, device=dev, dtype=dtype)


@torch.no_grad()
def fetch_and_compile_nemochonk_mtp_via_range(
    cartridge_dir: str,
    repo_id: str = DEFAULT_NEMOCHONK_MTP_REPO,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    expert_group_size: int = 64,
    expert_chunk_size: int = 32,
    tlb_slots: int = 256,
) -> Dict[str, Any]:
    """Stream-fetches ONLY the 2,081 NemoChonk MTP tensors via coalesced HTTP Range requests (~1.8 GiB)."""
    out_dir = os.path.abspath(cartridge_dir)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    base_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    def _http_get(url: str, byte_range: Optional[Tuple[int, int]] = None) -> bytes:
        hdrs = dict(base_headers)
        if byte_range is not None:
            hdrs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=240) as resp:
            return resp.read()

    idx_url = f"https://huggingface.co/{repo_id}/raw/main/consolidated.safetensors.index.json"
    idx_data = json.loads(_http_get(idx_url).decode("utf-8"))
    wm: Dict[str, str] = idx_data["weight_map"]
    mtp_keys = sorted(k for k in wm if k.startswith("mtp"))
    if not mtp_keys:
        raise RuntimeError(f"No `mtp*` keys found in {repo_id}")

    needed_shards = sorted({wm[k] for k in mtp_keys})
    print(f"[NemoChonk-MTP] Fetching headers for {len(needed_shards)} shards covering {len(mtp_keys)} MTP tensors...", flush=True)
    shard_headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    for sh in needed_shards:
        sh_url = f"https://huggingface.co/{repo_id}/resolve/main/{sh}"
        h_len = struct.unpack("<Q", _http_get(sh_url, (0, 7)))[0]
        h_bytes = _http_get(sh_url, (8, 8 + h_len - 1))
        shard_headers[sh] = (8 + h_len, json.loads(h_bytes.decode("utf-8")))

    _ST_DTYPE = {
        "BF16": (np.uint16, torch.bfloat16),
        "F16": (np.uint16, torch.float16),
        "F32": (np.uint32, torch.float32),
        "U8": (np.uint8, torch.uint8),
    }

    def _fetch_keys_coalesced(keys: Sequence[str], max_gap_bytes: int = 2 * 1024 * 1024) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[Tuple[int, int, str, Dict[str, Any]]]] = {}
        for k in keys:
            sh = wm[k]
            data_base, hdr = shard_headers[sh]
            info = hdr[k]
            b0 = data_base + int(info["data_offsets"][0])
            b1 = data_base + int(info["data_offsets"][1])
            by_shard.setdefault(sh, []).append((b0, b1, k, info))

        out_t: Dict[str, torch.Tensor] = {}
        for sh, items in by_shard.items():
            items.sort(key=lambda x: x[0])
            sh_url = f"https://huggingface.co/{repo_id}/resolve/main/{sh}"
            # Merge nearby spans into coalesced Range requests (<= 64 MiB per HTTP GET)
            groups: List[List[Tuple[int, int, str, Dict[str, Any]]]] = []
            for it in items:
                if (
                    groups
                    and it[0] - groups[-1][-1][1] <= max_gap_bytes
                    and it[1] - groups[-1][0][0] <= 64 * 1024 * 1024
                ):
                    groups[-1].append(it)
                else:
                    groups.append([it])
            for grp in groups:
                g_b0 = grp[0][0]
                g_b1 = grp[-1][1]
                raw = _http_get(sh_url, (g_b0, g_b1 - 1))
                mv = memoryview(raw)
                for b0, b1, k, info in grp:
                    np_dt, th_dt = _ST_DTYPE[info["dtype"]]
                    sub = bytearray(mv[b0 - g_b0 : b1 - g_b0])
                    arr = np.frombuffer(sub, dtype=np_dt).reshape(info["shape"])
                    t = torch.from_numpy(arr).view(th_dt).contiguous()
                    out_t[k] = t
        return out_t

    # 1. Fetch non-expert MTP tensors (skip qscale_weight calibration scales)
    non_exp_keys = [k for k in mtp_keys if ".experts." not in k and not k.endswith(".qscale_weight")]
    core_raw = _fetch_keys_coalesced(non_exp_keys)
    core_tensors: Dict[str, torch.Tensor] = {}
    for k, t in core_raw.items():
        if t.is_floating_point() and "router_biases" not in k:
            core_tensors[k] = t.to(dtype=dtype).contiguous()
        else:
            core_tensors[k] = t.contiguous()
    save_file(core_tensors, os.path.join(out_dir, "mtp_core.safetensors"))
    print(f"[NemoChonk-MTP] Saved mtp_core.safetensors ({len(core_tensors)} tensors).", flush=True)
    del core_raw, core_tensors

    # 2. Stream-fetch & pack 512 MXFP4 routed experts in chunks of `expert_chunk_size`
    E = 512
    D = 768
    I = 4096
    layout = ContiguousExpertPageLayout.compute(d_model=D, d_ffn=I, group_size=expert_group_size, is_gated=False)
    pages_cpu = torch.zeros((E, layout.page_bytes), dtype=torch.uint8, device="cpu")
    dev = torch.device(device)
    for s_e in range(0, E, expert_chunk_size):
        e_end = min(E, s_e + expert_chunk_size)
        chunk_keys: List[str] = []
        for e in range(s_e, e_end):
            chunk_keys.extend([
                f"mtp_layers.0.experts.{e}.w1.weight",
                f"mtp_layers.0.experts.{e}.w1.weight_scale",
                f"mtp_layers.0.experts.{e}.w2.weight",
                f"mtp_layers.0.experts.{e}.w2.weight_scale",
            ])
        raw_c = _fetch_keys_coalesced(chunk_keys)
        w1_u8 = torch.stack([raw_c[f"mtp_layers.0.experts.{e}.w1.weight"] for e in range(s_e, e_end)], dim=0).to(dev)
        w1_sc = torch.stack([raw_c[f"mtp_layers.0.experts.{e}.w1.weight_scale"] for e in range(s_e, e_end)], dim=0).to(dev)
        w2_u8 = torch.stack([raw_c[f"mtp_layers.0.experts.{e}.w2.weight"] for e in range(s_e, e_end)], dim=0).to(dev)
        w2_sc = torch.stack([raw_c[f"mtp_layers.0.experts.{e}.w2.weight_scale"] for e in range(s_e, e_end)], dim=0).to(dev)
        w1_bf = dequantize_mxfp4_gpu(w1_u8, w1_sc, out_dtype=dtype)
        w2_bf = dequantize_mxfp4_gpu(w2_u8, w2_sc, out_dtype=dtype)
        ch_pages, _ = quantize_pack_moe_experts_uint4(
            gate_up_weight=w1_bf,
            down_weight=w2_bf,
            group_size=expert_group_size,
            compute_device=device,
            expert_chunk_size=e_end - s_e,
            is_gated=False,
        )
        pages_cpu[s_e:e_end].copy_(ch_pages)
        del raw_c, w1_u8, w1_sc, w2_u8, w2_sc, w1_bf, w2_bf, ch_pages
        if e_end % 128 == 0 or e_end == E:
            print(f"[NemoChonk-MTP] Packed {e_end}/{E} MXFP4 MTP experts -> UINT4 2-mat pages", flush=True)

    save_file(
        {"pages": pages_cpu, "freq_rank": torch.arange(E, dtype=torch.int32)},
        os.path.join(out_dir, "mtp_experts.safetensors"),
    )
    del pages_cpu

    meta: Dict[str, Any] = {
        "format_version": NEMOCHONK_MTP_FORMAT_VERSION,
        "source_mtp_repo": repo_id,
        "d_model": 3072,
        "num_q_heads": 16,
        "num_kv_heads": 1,
        "head_dim": 256,
        "rms_norm_eps": 1e-5,
        "dsa_topk": 2048,
        "dsa_n_heads": 4,
        "dsa_head_dim": 128,
        "dsa_norm_eps": 1e-6,
        "num_experts": E,
        "top_k": 10,
        "routed_scale": 3.16,
        "expert_latent_dim": D,
        "moe_d_ffn": I,
        "clamp_scale": 16.0,
        "concat_order": "eh",
        "has_moe_experts": True,
        "experts_file": "mtp_experts.safetensors",
        "expert_layout": layout.to_dict(),
        "tlb_slots": min(E, max(16, int(tlb_slots))),
    }
    with open(os.path.join(out_dir, "mtp_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[NemoChonk-MTP] Ready! Saved mtp_meta.json ({E} experts, tlb_slots={meta['tlb_slots']}).", flush=True)
    return meta
