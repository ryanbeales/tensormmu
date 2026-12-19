"""Full-Model CUDA Graph Decode Runner for Mistral 5 / NemoChonk (`NemoChonkForConditionalGeneration`).

Captures the entire 40-layer NemoChonk decode pass (3-stream WideResidual + 32 Gated DeltaProduct
linear-attention layers + 8 NoPE Sparse MQA layers with DSA Lightning Indexer + 28 Latent Shortcut
MoE layers using L1/L2 `dp4a` kernels + final RMSNorm + `lm_head` + greedy argmax) into a single
`torch.cuda.CUDAGraph` per speculative decode width `M` (`M = 1..8`).

Key properties:
- Zero GPU->CPU `.item()` syncs during graph capture or replay.
- Exact `0.0-ulp` speculative rollback for all 32 GDP `conv_states` and `recur_states`.
- Zero-copy static KV + DSA indexer slabs (`[1, 1, cap, 256]` + `[1, cap, 128]`), dynamically
  growable in 4096-token increments while keeping total KV overhead under ~40 MiB per 4K context.
- Exact DSA Lightning Indexer masking inside the CUDA graph for both `kv_len <= dsa_topk` and
  `kv_len > dsa_topk` without any host control-flow branches.
"""

from __future__ import annotations

import gc
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from runtime.moe_expert_tlb import SparseMoETLBExperts
from runtime.nemochonk_kernels import nemochonk_gdp_recurrent_cuda


def _round_up_cap(needed: int, chunk: int = 4096) -> int:
    return max(chunk, ((int(needed) + chunk - 1) // chunk) * chunk)


class NemoChonkGraphDecodeRunner:
    """Drop-in CUDA Graph decode runner for `NemoChonkForConditionalGeneration`."""

    def __init__(
        self,
        model: nn.Module,
        moe_experts_by_layer: Dict[int, SparseMoETLBExperts],
        device: Optional[torch.device] = None,
        max_m: int = 8,
    ) -> None:
        self.model = model
        self.moe_experts_by_layer = moe_experts_by_layer
        self.max_m = max(1, min(16, int(os.environ.get("TMMU_NEMOCHONK_GRAPH_MAX_M", str(max_m)))))
        self.last_aux_hidden_gpu: Optional[torch.Tensor] = None

        self._supported = False
        self._text_model: Optional[nn.Module] = None
        self._layers: List[nn.Module] = []
        self._config: Optional[Any] = None
        self._gdp_indices: List[int] = []
        self._mqa_indices: List[int] = []
        self._moe_indices: List[int] = []
        self._gdp_bf16_params: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        if model.__class__.__name__ != "NemoChonkForConditionalGeneration":
            return
        inner = getattr(model, "model", None)
        text_model = getattr(inner, "language_model", None) if inner is not None else None
        if text_model is None or not hasattr(text_model, "layers") or not hasattr(text_model, "embed_tokens"):
            return

        dev = device
        if dev is None:
            try:
                dev = next(text_model.layers.parameters()).device
            except StopIteration:
                return
        if dev.type != "cuda" or not torch.cuda.is_available():
            return

        self.device = dev
        self._text_model = text_model
        self._layers = list(text_model.layers)
        self._config = text_model.config
        self._cpu_embed = hasattr(text_model.embed_tokens, "lookup_into_gpu")
        emb_w = getattr(text_model.embed_tokens, "weight", None)
        self._dtype = (
            getattr(text_model.embed_tokens, "dtype", None)
            or (emb_w.dtype if isinstance(emb_w, torch.Tensor) else None)
            or torch.bfloat16
        )
        self._hidden_size = int(self._config.hidden_size)
        self._num_streams = int(getattr(self._config, "wide_residual_num_streams", 3))
        self._residual_in_fp32 = bool(getattr(self._config, "residual_in_fp32", True))
        self._unemb_fp32 = bool(getattr(self._config, "unemb_logits_in_fp32", False))

        for idx, layer in enumerate(self._layers):
            mtype = getattr(layer, "mixer_type", None)
            if mtype == "gdp":
                mixer = layer.mixer
                if getattr(mixer, "qk_head_dim", 128) > 128 or getattr(mixer, "v_head_dim", 128) > 128:
                    return
                self._gdp_indices.append(idx)
                w_conv = torch.cat([mixer.q_conv1d, mixer.k_conv1d, mixer.v_conv1d], dim=0).to(
                    device=dev, dtype=self._dtype
                ).contiguous()
                self._gdp_bf16_params[idx] = (
                    mixer.A_log.detach().to(device=dev, dtype=torch.bfloat16).contiguous(),
                    mixer.dt_bias.detach().to(device=dev, dtype=torch.bfloat16).contiguous(),
                    mixer.o_norm.detach().to(device=dev, dtype=torch.bfloat16).contiguous(),
                    w_conv,
                )
            elif mtype == "sparse_mqa":
                self._mqa_indices.append(idx)
            else:
                return
            if getattr(layer, "ffn_type", None) == "moe":
                self._moe_indices.append(idx)

        self._supported = True

        # Static runtime state
        self.max_seq_cap: int = 0
        self.cur_seq_len: int = 0
        self._bound: bool = False
        self._pkv_cls: Optional[type] = None

        self._cur_pos_gpu: Optional[torch.Tensor] = None
        self._k_pos_slab: Optional[torch.Tensor] = None
        self._arange_m: Dict[int, torch.Tensor] = {}

        # Static GDP states
        self._conv_states: Dict[int, torch.Tensor] = {}
        self._recur_states: Dict[int, torch.Tensor] = {}
        self._step_recur_states: Dict[int, torch.Tensor] = {}
        self._step_conv_xfull: Dict[int, torch.Tensor] = {}

        # Static Sparse-MQA KV + DSA Indexer slabs
        self._k_slabs: Dict[int, torch.Tensor] = {}
        self._v_slabs: Dict[int, torch.Tensor] = {}
        self._k_idx_slabs: Dict[int, torch.Tensor] = {}

        # Captured CUDA graphs per M
        self._graph_pool: Optional[Any] = None
        self._graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self._in_ids: Dict[int, torch.Tensor] = {}
        self._in_embeds: Dict[int, torch.Tensor] = {}
        self._out_hidden: Dict[int, torch.Tensor] = {}
        self._out_logits: Dict[int, torch.Tensor] = {}
        self._out_preds: Dict[int, torch.Tensor] = {}

    @property
    def is_supported(self) -> bool:
        return self._supported and self._all_moe_mapped()

    @property
    def active_graph_mode(self) -> str:
        if not self._supported:
            return "disabled"
        if self._all_moe_mapped():
            return "full_graph"
        return "disabled"

    def _all_moe_mapped(self) -> bool:
        if not self.moe_experts_by_layer:
            return True
        return all(
            getattr(m.tlb_cache, "all_experts_mapped", False)
            and m.use_fused_kernels
            and m._cuda_launcher is not None
            for m in self.moe_experts_by_layer.values()
        )

    def configure_aux_hidden_capture(self, *args: Any, **kwargs: Any) -> None:
        return None

    def invalidate_graphs(self) -> None:
        self._graphs.clear()
        self._in_ids.clear()
        self._in_embeds.clear()
        self._out_hidden.clear()
        self._out_logits.clear()
        self._out_preds.clear()
        self._graph_pool = None

    def release(self) -> None:
        self.invalidate_graphs()
        self._conv_states.clear()
        self._recur_states.clear()
        self._step_recur_states.clear()
        self._step_conv_xfull.clear()
        self._k_slabs.clear()
        self._v_slabs.clear()
        self._k_idx_slabs.clear()
        self._cur_pos_gpu = None
        self._k_pos_slab = None
        self._arange_m.clear()
        self.max_seq_cap = 0
        self.cur_seq_len = 0
        self._bound = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_static_buffers(self, target_cap: int) -> None:
        dev = self.device
        if self._cur_pos_gpu is None:
            self._cur_pos_gpu = torch.zeros((1,), dtype=torch.long, device=dev)
        if not self._arange_m:
            for m in range(1, self.max_m + 1):
                self._arange_m[m] = torch.arange(m, dtype=torch.long, device=dev)

        # Allocate GDP state buffers once
        if not self._recur_states:
            for li in self._gdp_indices:
                mixer = self._layers[li].mixer
                d_tot = int(mixer.d_q + mixer.d_k + mixer.d_v)
                pad_len = int(mixer.conv_kernel_size) - 1
                H = int(mixer.n_heads)
                Dv = int(mixer.v_head_dim)
                Dk = int(mixer.qk_head_dim)
                self._conv_states[li] = torch.zeros((1, d_tot, pad_len), dtype=self._dtype, device=dev)
                self._recur_states[li] = torch.zeros((1, H, Dv, Dk), dtype=torch.float32, device=dev)
                self._step_recur_states[li] = torch.empty((self.max_m, 1, H, Dv, Dk), dtype=torch.float32, device=dev)
                self._step_conv_xfull[li] = torch.empty(
                    (1, d_tot, pad_len + self.max_m), dtype=self._dtype, device=dev
                )

        # Allocate or grow Sparse-MQA slabs
        if target_cap > self.max_seq_cap:
            new_cap = _round_up_cap(target_cap, 4096)
            old_cap = self.max_seq_cap
            self.invalidate_graphs()
            self._k_pos_slab = torch.arange(new_cap, dtype=torch.long, device=dev).unsqueeze(0)  # [1, cap]
            for li in self._mqa_indices:
                mixer = self._layers[li].mixer
                n_kv = int(mixer.num_kv_heads)
                hd = int(mixer.head_dim)
                d_idx = int(mixer.dsa_head_dim)
                new_k = torch.zeros((1, n_kv, new_cap, hd), dtype=self._dtype, device=dev)
                new_v = torch.zeros((1, n_kv, new_cap, hd), dtype=self._dtype, device=dev)
                new_ki = torch.zeros((1, new_cap, d_idx), dtype=self._dtype, device=dev)
                if old_cap > 0 and li in self._k_slabs:
                    copy_n = min(old_cap, self.cur_seq_len)
                    if copy_n > 0:
                        new_k[:, :, :copy_n, :].copy_(self._k_slabs[li][:, :, :copy_n, :])
                        new_v[:, :, :copy_n, :].copy_(self._v_slabs[li][:, :, :copy_n, :])
                        new_ki[:, :copy_n, :].copy_(self._k_idx_slabs[li][:, :copy_n, :])
                self._k_slabs[li] = new_k
                self._v_slabs[li] = new_v
                self._k_idx_slabs[li] = new_ki
            self.max_seq_cap = new_cap

    @torch.no_grad()
    def bind_prefill_cache(
        self,
        pkv: Any,
        seq_len: int,
        max_total_len: int = 4096,
        min_init_cap: int = 0,
        evict_source: bool = False,
        rope_delta: int = 0,
    ) -> bool:
        if not self.is_supported or pkv is None:
            return False
        if not (hasattr(pkv, "conv_states") and hasattr(pkv, "recur_states") and hasattr(pkv, "key_cache")):
            return False

        self._pkv_cls = pkv.__class__
        needed = max(int(seq_len) + self.max_m + 64, int(min_init_cap))
        target_cap = min(max(_round_up_cap(needed, 4096), 4096), _round_up_cap(max(int(max_total_len), needed), 4096))
        self._ensure_static_buffers(target_cap)

        # Copy GDP states
        for li in self._gdp_indices:
            cs = pkv.conv_states[li]
            if cs is not None:
                self._conv_states[li].copy_(cs.to(device=self.device, dtype=self._dtype, non_blocking=True))
            else:
                self._conv_states[li].zero_()
            rs = pkv.recur_states[li]
            if rs is not None:
                self._recur_states[li].copy_(rs.to(device=self.device, dtype=torch.float32, non_blocking=True))
            else:
                self._recur_states[li].zero_()
            if evict_source:
                pkv.conv_states[li] = None
                pkv.recur_states[li] = None

        # Copy Sparse-MQA KV + DSA indexer states
        for li in self._mqa_indices:
            kc = pkv.key_cache[li]
            vc = pkv.value_cache[li]
            kic = pkv.indexer_k_cache[li]
            if kc is not None and vc is not None:
                k_n = int(kc.shape[2])
                if k_n > self.max_seq_cap:
                    self._ensure_static_buffers(k_n + self.max_m + 64)
                self._k_slabs[li][:, :, :k_n, :].copy_(kc.to(device=self.device, dtype=self._dtype, non_blocking=True))
                self._v_slabs[li][:, :, :k_n, :].copy_(vc.to(device=self.device, dtype=self._dtype, non_blocking=True))
                if kic is not None:
                    self._k_idx_slabs[li][:, :k_n, :].copy_(
                        kic.to(device=self.device, dtype=self._dtype, non_blocking=True)
                    )
            if evict_source:
                pkv.key_cache[li] = None
                pkv.value_cache[li] = None
                pkv.indexer_k_cache[li] = None

        self.cur_seq_len = int(seq_len)
        assert self._cur_pos_gpu is not None
        self._cur_pos_gpu.fill_(self.cur_seq_len)
        self._bound = True
        return True

    def can_run_step(self, M: int) -> bool:
        if not self._bound or not self.is_supported:
            return False
        if M < 1 or M > self.max_m:
            return False
        return True

    def _run_gdp_graph_layer(self, li: int, mixer: nn.Module, x_mix: torch.Tensor, M: int) -> torch.Tensor:
        q0 = mixer.q_proj(x_mix)
        k0 = mixer.k_proj(x_mix)
        v0 = mixer.v_proj(x_mix)
        z = mixer.o_gate_proj(x_mix)
        a = mixer.decay_proj(x_mix)
        b = mixer.beta_proj(x_mix)

        A_bf, dt_bf, on_bf, w_conv = self._gdp_bf16_params[li]
        pad_len = int(mixer.conv_kernel_size) - 1
        d_tot = int(mixer.d_q + mixer.d_k + mixer.d_v)

        qkv = torch.cat([q0, k0, v0], dim=-1).transpose(1, 2)  # [1, d_tot, M]
        x_full = torch.cat([self._conv_states[li], qkv], dim=-1)  # [1, d_tot, pad_len + M]
        if M > 1:
            self._step_conv_xfull[li][:, :, : pad_len + M].copy_(x_full)
        self._conv_states[li].copy_(x_full[:, :, -pad_len:])

        if M == 1:
            conv_out = (x_full.float() * w_conv.float().unsqueeze(0)).sum(dim=-1, keepdim=True).to(x_full.dtype)
        else:
            conv_out = F.conv1d(x_full, w_conv.unsqueeze(1), bias=None, stride=1, padding=0, groups=d_tot)

        conv_out = F.silu(conv_out).transpose(1, 2)  # [1, M, d_tot]
        q_tilde, k_tilde, v_tilde = torch.split(conv_out, [mixer.d_q, mixer.d_k, mixer.d_v], dim=-1)

        H = int(mixer.n_heads)
        P = int(mixer.num_householder)
        Dk = int(mixer.qk_head_dim)
        Dv = int(mixer.v_head_dim)

        q_bf = q_tilde.view(1, M, H, Dk).to(torch.bfloat16)
        k_bf = k_tilde.view(1, M, H, P, Dk).to(torch.bfloat16)
        v_bf = v_tilde.view(1, M, H, P, Dv).to(torch.bfloat16)
        z_bf = z.view(1, M, H, Dv).to(torch.bfloat16)
        a_bf = a.view(1, M, H).to(torch.bfloat16)
        b_bf = b.view(1, M, H, P).to(torch.bfloat16)

        step_buf = self._step_recur_states[li][:M] if M > 1 else None
        u_bf = nemochonk_gdp_recurrent_cuda(
            q_bf,
            k_bf,
            v_bf,
            z_bf,
            a_bf,
            b_bf,
            A_bf,
            dt_bf,
            on_bf,
            self._recur_states[li],
            has_init_state=True,
            decay_lower_bound=mixer.decay_lower_bound,
            rms_norm_eps=mixer.rms_norm_eps,
            step_states_f32=step_buf,
        )
        return mixer.o_proj(u_bf.reshape(1, M, mixer.d_o).to(x_mix.dtype))

    def _run_mqa_graph_layer(self, li: int, mixer: nn.Module, x_mix: torch.Tensor, M: int) -> torch.Tensor:
        dtype = x_mix.dtype
        q = mixer.q_proj(x_mix).view(1, M, mixer.num_heads, mixer.head_dim).transpose(1, 2)
        k = mixer.k_proj(x_mix).view(1, M, mixer.num_kv_heads, mixer.head_dim).transpose(1, 2)
        v = mixer.v_proj(x_mix).view(1, M, mixer.num_kv_heads, mixer.head_dim).transpose(1, 2)

        k_idx = F.layer_norm(
            mixer.indexer_wk(x_mix).float(),
            (mixer.dsa_head_dim,),
            mixer.indexer_k_norm.weight.float(),
            mixer.indexer_k_norm.bias.float(),
            mixer.dsa_norm_eps,
        ).to(dtype)  # [1, M, D_idx]

        assert self._cur_pos_gpu is not None and self._k_pos_slab is not None
        write_idx = self._cur_pos_gpu + self._arange_m[M]  # [M]
        self._k_slabs[li].index_copy_(2, write_idx, k)
        self._v_slabs[li].index_copy_(2, write_idx, v)
        self._k_idx_slabs[li].index_copy_(1, write_idx, k_idx)

        # Causal mask over static slab: k_pos <= q_pos automatically excludes unpopulated positions > cur_pos+M-1!
        allowed = (self._k_pos_slab <= write_idx.unsqueeze(1)).unsqueeze(0)  # [1, M, cap]

        if self.max_seq_cap > int(mixer.dsa_topk):
            q_in = F.layer_norm(
                x_mix.float(),
                (mixer.hidden_size,),
                mixer.indexer_q_input_norm.weight.float(),
                mixer.indexer_q_input_norm.bias.float(),
                mixer.dsa_norm_eps,
            ).to(dtype)
            q_idx = mixer.indexer_wq_b(q_in).view(1, M, mixer.dsa_n_heads, mixer.dsa_head_dim).float()
            w_idx = mixer.indexer_weights_proj(x_mix).float() * mixer.dsa_weight_scale  # [1, M, H_idx]
            dot = torch.einsum("bthd,bsd->bths", q_idx, self._k_idx_slabs[li].float())
            idx_scores = (F.relu(dot) * w_idx.unsqueeze(-1)).sum(dim=2)  # [1, M, cap]
            idx_scores = idx_scores.masked_fill(~allowed, float("-inf"))
            topk_indices = torch.topk(idx_scores, k=int(mixer.dsa_topk), dim=-1).indices
            sparse_allowed = torch.zeros_like(allowed)
            sparse_allowed.scatter_(-1, topk_indices, True)
            allowed = allowed & sparse_allowed

        k_exp = self._k_slabs[li].expand(-1, mixer.num_heads, -1, -1)
        v_exp = self._v_slabs[li].expand(-1, mixer.num_heads, -1, -1)
        attn_bias = torch.zeros((1, 1, M, self.max_seq_cap), dtype=q.dtype, device=q.device)
        attn_bias.masked_fill_(~allowed.unsqueeze(1), torch.finfo(q.dtype).min)
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, scale=mixer.scale)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, M, mixer.num_heads * mixer.head_dim)
        return mixer.o_proj(attn_out)

    def _run_moe_graph_layer(self, ffn: nn.Module, streams_pre: torch.Tensor, x_shared: torch.Tensor, M: int) -> torch.Tensor:
        x_sc = ffn.shortcut_moe_pre_norm(ffn.shortcut_moe_reader(streams_pre))
        dtype = x_sc.dtype

        router_logits = F.linear(x_sc.float(), ffn.gate.weight.float())
        router_scores = torch.sigmoid(router_logits)
        if ffn.router_bias_space == "score":
            sel_scores = router_scores + ffn.router_biases.float()
        else:
            sel_scores = router_logits + ffn.router_biases.float()

        topk_idx = torch.topk(sel_scores, k=ffn.top_k, dim=-1).indices  # [1, M, K]
        topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * ffn.routed_scale

        z_in = ffn.routed_expert_down_proj(x_sc).reshape(M, ffn.expert_latent_dim)
        flat_idx = topk_idx.reshape(M, ffn.top_k)
        flat_w = topk_w.reshape(M, ffn.top_k)

        exp_mod = ffn.experts
        if isinstance(exp_mod, SparseMoETLBExperts) and exp_mod._cuda_launcher is not None:
            x_bf = z_in.contiguous() if z_in.dtype == torch.bfloat16 else z_in.to(torch.bfloat16).contiguous()
            idx_i64 = flat_idx.contiguous() if flat_idx.dtype == torch.int64 else flat_idx.to(torch.int64).contiguous()
            w_f32 = flat_w.contiguous() if flat_w.dtype == torch.float32 else flat_w.float().contiguous()
            out_bf = torch.empty((M, exp_mod.d_model), dtype=torch.bfloat16, device=x_bf.device)
            tc = exp_mod.tlb_cache
            exp_mod._cuda_launcher.launch(
                x_bf16=x_bf,
                top_k_idx_i64=idx_i64,
                top_k_w_f32=w_f32,
                tlb_pages=tc.tlb_pages,
                expert_to_slot=tc.gpu_expert_to_slot,
                out_bf16=out_bf,
                l2_zero_copy_dev_ptr=tc.l2_zero_copy_dev_ptr,
                l2_wina_dev_ptr=tc.l2_wina_dev_ptr,
                wina_keep_ratio=tc.wina_keep_ratio,
                l1_is_wina_q3=(tc.l1_bits == 3),
                l1_is_rht64=tc.rht64_enabled,
                l1_is_wina_q2=(tc.l1_bits == 2),
            )
            z_out = out_bf
        else:
            z_out = exp_mod(z_in, flat_idx, flat_w)

        z_out = ffn.routed_expert_norm(z_out.to(dtype).view(1, M, ffn.expert_latent_dim))
        u_routed = ffn.routed_expert_up_proj(z_out)

        c_sh = ffn.clamp_scale * torch.tanh(ffn.shared_w1(x_shared).float() / ffn.clamp_scale)
        u_shared = ffn.shared_w2(F.relu(c_sh).pow(2).to(dtype))
        return u_routed + u_shared

    def _forward_decode_body(
        self,
        input_ids: Optional[torch.Tensor],
        M: int,
        in_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._text_model is not None
        embeds = in_embeds if in_embeds is not None else self._text_model.embed_tokens(input_ids)  # [1, M, D]
        stream_dtype = torch.float32 if self._residual_in_fp32 else embeds.dtype
        streams = embeds.to(stream_dtype).unsqueeze(2).expand(1, M, self._num_streams, self._hidden_size).contiguous()

        for li, layer in enumerate(self._layers):
            streams_pre = streams
            x_mix = layer.attention_norm(layer.attention_connection.reader(streams_pre))
            if layer.mixer_type == "gdp":
                u_mix = self._run_gdp_graph_layer(li, layer.mixer, x_mix, M)
            else:
                u_mix = self._run_mqa_graph_layer(li, layer.mixer, x_mix, M)
            streams_mid = layer.attention_connection.writer(streams_pre, u_mix)

            if layer.ffn_type == "none":
                streams = streams_mid
                continue

            x_ffn = layer.ffn_norm(layer.ffn_connection.reader(streams_mid))
            if layer.ffn_type == "dense":
                u_ffn = layer.ffn(x_ffn)
            else:
                u_ffn = self._run_moe_graph_layer(layer.ffn, streams_pre, x_ffn, M)
            streams = layer.ffn_connection.writer(streams_mid, u_ffn)

        hidden = self._text_model.norm(self._text_model.wide_residual_readout(streams))  # [1, M, D]
        logits = self.model.lm_head(hidden)  # [1, M, V]
        if self._unemb_fp32 and logits.dtype != torch.float32:
            logits = logits.float()
        preds = logits[0].argmax(dim=-1)  # [M]
        return hidden, logits, preds

    @torch.no_grad()
    def _capture_for_m(self, M: int) -> None:
        if M in self._graphs:
            return
        dev = self.device
        # Snapshot live GDP states before warmup/capture so capture never corrupts active conversation state!
        saved_conv = {li: t.clone() for li, t in self._conv_states.items()}
        saved_recur = {li: t.clone() for li, t in self._recur_states.items()}
        saved_k = {li: self._k_slabs[li][:, :, self.cur_seq_len : self.cur_seq_len + M, :].clone() for li in self._mqa_indices}
        saved_v = {li: self._v_slabs[li][:, :, self.cur_seq_len : self.cur_seq_len + M, :].clone() for li in self._mqa_indices}
        saved_ki = {li: self._k_idx_slabs[li][:, self.cur_seq_len : self.cur_seq_len + M, :].clone() for li in self._mqa_indices}

        in_ids = torch.zeros((1, M), dtype=torch.long, device=dev)
        in_embeds = (
            torch.zeros((1, M, self._hidden_size), dtype=self._dtype, device=dev)
            if self._cpu_embed
            else None
        )

        # Warmup on a side stream (required by PyTorch CUDA Graph capture best practices)
        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                _ = self._forward_decode_body(in_ids, M, in_embeds=in_embeds)
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        torch.cuda.synchronize(dev)

        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            h_out, logits_out, preds_out = self._forward_decode_body(in_ids, M, in_embeds=in_embeds)

        torch.cuda.synchronize(dev)

        # Restore exact live states
        for li, t in saved_conv.items():
            self._conv_states[li].copy_(t)
        for li, t in saved_recur.items():
            self._recur_states[li].copy_(t)
        for li in self._mqa_indices:
            self._k_slabs[li][:, :, self.cur_seq_len : self.cur_seq_len + M, :].copy_(saved_k[li])
            self._v_slabs[li][:, :, self.cur_seq_len : self.cur_seq_len + M, :].copy_(saved_v[li])
            self._k_idx_slabs[li][:, self.cur_seq_len : self.cur_seq_len + M, :].copy_(saved_ki[li])

        self._graphs[M] = g
        self._in_ids[M] = in_ids
        if in_embeds is not None:
            self._in_embeds[M] = in_embeds
        self._out_hidden[M] = h_out
        self._out_logits[M] = logits_out
        self._out_preds[M] = preds_out

    @torch.no_grad()
    def ensure_captured(self, m_list: List[int]) -> None:
        if not self._bound or not self.is_supported:
            return
        for m in m_list:
            mi = int(m)
            if 1 <= mi <= self.max_m and mi not in self._graphs:
                self._capture_for_m(mi)

    @torch.no_grad()
    def step(
        self,
        token_ids: List[int],
        return_logits: bool = False,
    ) -> Tuple[List[int], torch.Tensor, Optional[torch.Tensor]]:
        M = len(token_ids)
        if not self._bound or M < 1 or M > self.max_m:
            raise RuntimeError(f"NemoChonkGraphDecodeRunner.step invalid state: bound={self._bound}, M={M}")
        if self.cur_seq_len + M > self.max_seq_cap:
            self._ensure_static_buffers(self.cur_seq_len + M + 256)
        if M not in self._graphs:
            self._capture_for_m(M)

        assert self._cur_pos_gpu is not None
        self._cur_pos_gpu.fill_(self.cur_seq_len)
        if self._cpu_embed:
            assert self._text_model is not None
            self._text_model.embed_tokens.lookup_into_gpu([int(t) for t in token_ids], self._in_embeds[M])
        else:
            self._in_ids[M].copy_(torch.tensor([token_ids], dtype=torch.long, device=self.device))
        self._graphs[M].replay()

        pred_ids = self._out_preds[M].tolist()
        h_out = self._out_hidden[M]
        logits_out = self._out_logits[M] if return_logits else None
        return pred_ids, h_out, logits_out

    @torch.no_grad()
    def finalize_step(self, M: int, eff_kv_add: int) -> None:
        if not self._bound:
            return
        eff_add = max(1, min(int(M), int(eff_kv_add)))
        if eff_add < int(M):
            for li in self._gdp_indices:
                pad_len = int(self._layers[li].mixer.conv_kernel_size) - 1
                self._recur_states[li].copy_(self._step_recur_states[li][eff_add - 1])
                self._conv_states[li].copy_(self._step_conv_xfull[li][:, :, eff_add : eff_add + pad_len])
        self.cur_seq_len += eff_add
        if self._cur_pos_gpu is not None:
            self._cur_pos_gpu.fill_(self.cur_seq_len)

    def can_export_cache_to_cpu(self) -> bool:
        return self._bound and self._pkv_cls is not None and self._config is not None

    @torch.no_grad()
    def export_cache_to_cpu(self) -> Optional[Any]:
        if not self.can_export_cache_to_cpu():
            return None
        assert self._pkv_cls is not None and self._config is not None
        cpu = torch.device("cpu")
        pkv = self._pkv_cls(self._config)
        n = int(self.cur_seq_len)
        for li in self._gdp_indices:
            pkv.conv_states[li] = self._conv_states[li].detach().to(device=cpu, copy=True)
            pkv.recur_states[li] = self._recur_states[li].detach().to(device=cpu, copy=True)
        for li in self._mqa_indices:
            pkv.key_cache[li] = self._k_slabs[li][:, :, :n, :].detach().to(device=cpu, copy=True)
            pkv.value_cache[li] = self._v_slabs[li][:, :, :n, :].detach().to(device=cpu, copy=True)
            pkv.indexer_k_cache[li] = self._k_idx_slabs[li][:, :n, :].detach().to(device=cpu, copy=True)
        pkv._seen_tokens = n
        return pkv
