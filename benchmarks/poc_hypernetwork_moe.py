"""
PoC #5: Hypernetwork / Shared MLP Generator for Cold MoE Experts (Gap #5)
=========================================================================
Tests whether the coldest 64 experts (of 128) in Qwen3-30B-A3B Layer 1 can be
replaced by a compact shared MLP generator G_theta + per-expert latent code z_e,
evaluated via **functional distillation** on strictly disjoint unseen OOD hidden
states (never just weight-space MSE).

Compares at matched VRAM parameter budgets (~20x, ~10x, ~5x smaller than BF16):
  1. Direct Output Hypernetwork:   y_e(x) = G_theta(x, z_e)
     Shared 2-layer SwiGLU MLP with FiLM conditioning from per-expert z_e.
  2. Low-Rank Factor Hypernetwork: G_theta(z_e) -> (W_gate_e, W_up_e, W_down_e)
     Shared nonlinear MLP generator synthesizing rank-r SwiGLU factors on-the-fly.
  3. Baselines (equal VRAM budget):
     - Per-Expert Weight-Space SVD (raw truncated SVD of gate/up/down).
     - Per-Expert Activation-Aware SVD (whitened on X_cal / H_cal, SVD-LLM style).

Also benchmarks real RTX 4090 batch-1 decode latency and analytical RTX 5060 Ti
VRAM bandwidth latency vs. PCIe Gen4 x8 UINT3/BF16 expert streaming.

Usage:
  .venv\\Scripts\\python.exe benchmarks\\poc_hypernetwork_moe.py
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.poc_nonquant_compression import fetch_tensors_from_hf, hf_resolve_url, http_get_bytes
from benchmarks.poc_activation_space_moe import (
    get_disjoint_token_ids,
    rms_norm,
    run_qwen3_attn,
    run_qwen3_moe_layer,
)


# ---------------------------------------------------------------------------
# 1. Exact Teacher Forward & Cold-64 Expert Selection
# ---------------------------------------------------------------------------

def load_layer1_data(
    model_id: str,
    cache_dir_root: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    token = os.environ.get("HF_TOKEN")
    cache_dir = Path(cache_dir_root) / model_id.replace("/", "__")
    cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))

    num_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // num_heads)
    rope_theta = cfg.get("rope_theta", 1_000_000.0)
    eps = cfg.get("rms_norm_eps", 1e-6)

    req_names = [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.1.input_layernorm.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.self_attn.v_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.self_attn.q_norm.weight",
        "model.layers.1.self_attn.k_norm.weight",
        "model.layers.1.post_attention_layernorm.weight",
        "model.layers.1.mlp.gate.weight",
    ]
    for e in range(num_experts):
        req_names.extend([
            f"model.layers.0.mlp.experts.{e}.gate_proj.weight",
            f"model.layers.0.mlp.experts.{e}.up_proj.weight",
            f"model.layers.0.mlp.experts.{e}.down_proj.weight",
            f"model.layers.1.mlp.experts.{e}.gate_proj.weight",
            f"model.layers.1.mlp.experts.{e}.up_proj.weight",
            f"model.layers.1.mlp.experts.{e}.down_proj.weight",
        ])

    cal_ids, ood_ids = get_disjoint_token_ids(model_id, cache_dir, token=token)
    tensors = fetch_tensors_from_hf(model_id, req_names, cache_dir, token=token)

    def forward_to_L1(ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            embed = tensors["model.embed_tokens.weight"]
            x = embed[ids.squeeze(0)].unsqueeze(0).to(device)
            x = run_qwen3_attn(x, tensors, 0, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            x = run_qwen3_moe_layer(x, tensors, 0, num_experts, top_k, eps)
            x = run_qwen3_attn(x, tensors, 1, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            return rms_norm(
                x, tensors["model.layers.1.post_attention_layernorm.weight"].to(device), eps
            ).squeeze(0).float()

    t0 = time.time()
    X_cal = forward_to_L1(cal_ids)
    X_ood = forward_to_L1(ood_ids)
    print(
        f"  Exact Layer-1 activations: X_cal={tuple(X_cal.shape)}, X_ood={tuple(X_ood.shape)} "
        f"({time.time() - t0:.2f}s)"
    )

    gate = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] for e in range(num_experts)])
    up = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] for e in range(num_experts)])
    down = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)])
    router_w = tensors["model.layers.1.mlp.gate.weight"].to(device=device, dtype=torch.float32)

    # Identify coldest 64 experts on calibration set (by top-8 selection count, tie-broken by prob mass)
    with torch.no_grad():
        logits_cal = F.linear(X_cal, router_w)
        probs_cal = F.softmax(logits_cal, dim=-1)
        _, top_idx_cal = torch.topk(probs_cal, k=top_k, dim=-1)
        counts = torch.bincount(top_idx_cal.reshape(-1), minlength=num_experts).float()
        prob_mass = probs_cal.sum(dim=0)
        hotness_score = counts * 1e4 + prob_mass
        order = torch.argsort(hotness_score)  # ascending: coldest first
        cold_ids = order[:64].cpu().tolist()
        hot_ids = order[64:].cpu().tolist()

        # OOD routing assignments
        logits_ood = F.linear(X_ood, router_w)
        probs_ood = F.softmax(logits_ood, dim=-1)
        top_w_ood, top_idx_ood = torch.topk(probs_ood, k=top_k, dim=-1)
        top_w_ood = top_w_ood / top_w_ood.sum(dim=-1, keepdim=True)

    cold_counts_cal = counts[cold_ids]
    hot_counts_cal = counts[hot_ids]
    cold_set = set(cold_ids)
    ood_cold_routes = sum(1 for idx in top_idx_ood.reshape(-1).cpu().tolist() if idx in cold_set)
    ood_total_routes = top_idx_ood.numel()
    print(
        f"  Cold-64 experts (on X_cal): mean={cold_counts_cal.mean():.1f}, max={cold_counts_cal.max():.0f} routes | "
        f"Hot-64: mean={hot_counts_cal.mean():.1f}, min={hot_counts_cal.min():.0f} routes"
    )
    print(
        f"  OOD routing to Cold-64: {ood_cold_routes}/{ood_total_routes} "
        f"({100.0 * ood_cold_routes / ood_total_routes:.1f}% of top-8 slots)"
    )

    return {
        "X_cal": X_cal,
        "X_ood": X_ood,
        "gate": gate,
        "up": up,
        "down": down,
        "router_w": router_w,
        "cold_ids": cold_ids,
        "hot_ids": hot_ids,
        "top_w_ood": top_w_ood,
        "top_idx_ood": top_idx_ood,
        "top_k": top_k,
    }


@torch.no_grad()
def compute_teacher_outputs(
    X: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    expert_ids: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Returns exact teacher outputs Y [len(expert_ids), T, H] in float32."""
    T, H = X.shape
    Y = torch.empty((len(expert_ids), T, H), device=device, dtype=torch.float32)
    for i, e in enumerate(expert_ids):
        wg = gate[e].to(device=device, dtype=torch.float32)
        wu = up[e].to(device=device, dtype=torch.float32)
        wd = down[e].to(device=device, dtype=torch.float32)
        Y[i] = (F.silu(X @ wg.T) * (X @ wu.T)) @ wd.T
    return Y


@torch.no_grad()
def compute_layer_ood_metrics(
    Y_hat_cold: torch.Tensor,  # [64, T_ood, H]
    Y_true_cold: torch.Tensor,  # [64, T_ood, H]
    Y_true_hot: torch.Tensor,   # [64, T_ood, H]
    cold_ids: List[int],
    hot_ids: List[int],
    top_w_ood: torch.Tensor,
    top_idx_ood: torch.Tensor,
) -> Dict[str, float]:
    """
    Evaluates:
      1. All-OOD cold-expert functional cosine sim & relative L2 error (64 x T_ood).
      2. Routed-OOD cold-expert cosine sim & relative L2 error (only actual top-8 cold hits).
      3. Full Layer-1 MoE output cosine sim & relative L2 error (Hot-64 exact + Cold-64 approx).
    """
    # 1. All-OOD across all 64 cold experts
    rel_all = float(torch.linalg.norm(Y_hat_cold - Y_true_cold) / torch.linalg.norm(Y_true_cold))
    cos_all = float(F.cosine_similarity(Y_hat_cold.reshape(-1), Y_true_cold.reshape(-1), dim=0))

    # Per-expert mean cosine sim
    per_exp_cos = F.cosine_similarity(
        Y_hat_cold.reshape(len(cold_ids), -1),
        Y_true_cold.reshape(len(cold_ids), -1),
        dim=-1,
    )
    cos_exp_mean = float(per_exp_cos.mean())
    cos_exp_min = float(per_exp_cos.min())

    # 2 & 3. Routed-OOD & Full Layer-1 MoE
    T_ood, H = Y_true_cold.shape[1], Y_true_cold.shape[2]
    device = Y_true_cold.device
    cold_map = {e: i for i, e in enumerate(cold_ids)}
    hot_map = {e: i for i, e in enumerate(hot_ids)}

    y_layer_true = torch.zeros((T_ood, H), device=device, dtype=torch.float32)
    y_layer_hat = torch.zeros((T_ood, H), device=device, dtype=torch.float32)
    routed_true_list = []
    routed_hat_list = []

    top_idx_cpu = top_idx_ood.cpu().tolist()
    for t in range(T_ood):
        for s, e in enumerate(top_idx_cpu[t]):
            w = top_w_ood[t, s]
            if e in hot_map:
                idx = hot_map[e]
                v = Y_true_hot[idx, t] * w
                y_layer_true[t] += v
                y_layer_hat[t] += v
            else:
                idx = cold_map[e]
                vt = Y_true_cold[idx, t]
                vh = Y_hat_cold[idx, t]
                y_layer_true[t] += vt * w
                y_layer_hat[t] += vh * w
                routed_true_list.append(vt)
                routed_hat_list.append(vh)

    rt = torch.stack(routed_true_list)
    rh = torch.stack(routed_hat_list)
    rel_routed = float(torch.linalg.norm(rh - rt) / torch.linalg.norm(rt))
    cos_routed = float(F.cosine_similarity(rh.reshape(-1), rt.reshape(-1), dim=0))

    rel_layer = float(torch.linalg.norm(y_layer_hat - y_layer_true) / torch.linalg.norm(y_layer_true))
    cos_layer = float(F.cosine_similarity(y_layer_hat.reshape(-1), y_layer_true.reshape(-1), dim=0))
    cos_tok_mean = float(F.cosine_similarity(Y_hat_cold, Y_true_cold, dim=-1).mean())
    cos_layer_tok = float(F.cosine_similarity(y_layer_hat, y_layer_true, dim=-1).mean())

    return {
        "cos_all": cos_all,
        "rel_all": rel_all,
        "cos_tok_mean": cos_tok_mean,
        "cos_exp_mean": cos_exp_mean,
        "cos_exp_min": cos_exp_min,
        "cos_routed": cos_routed,
        "rel_routed": rel_routed,
        "cos_layer": cos_layer,
        "cos_layer_tok": cos_layer_tok,
        "rel_layer": rel_layer,
    }


# ---------------------------------------------------------------------------
# 2. Method 1: Direct Output Hypernetwork y_e(x) = G_theta(x, z_e)
# ---------------------------------------------------------------------------

class DirectOutputHyperNet(nn.Module):
    """
    Shared 2-layer SwiGLU MLP with FiLM conditioning from per-expert latent z_e:
      - Input FiLM:  x' = x * (1 + gamma_x(z_e)) + beta_x(z_e)
      - Gate / Up:   g = SiLU(W_g x' * (1 + gamma_g(z_e)) + beta_g(z_e))
                     u =      W_u x' * (1 + gamma_u(z_e)) + beta_u(z_e)
      - Down + Out:  y = W_d (g * u) * (1 + gamma_o(z_e)) + beta_o(z_e)
    """

    def __init__(self, num_cold: int, hidden_dim: int, mlp_width: int, latent_dim: int = 256):
        super().__init__()
        self.num_cold = num_cold
        self.hidden_dim = hidden_dim
        self.mlp_width = mlp_width
        self.latent_dim = latent_dim

        self.z = nn.Parameter(torch.randn(num_cold, latent_dim) * 0.05)
        self.w_gate = nn.Linear(hidden_dim, mlp_width, bias=False)
        self.w_up = nn.Linear(hidden_dim, mlp_width, bias=False)
        self.w_down = nn.Linear(mlp_width, hidden_dim, bias=False)
        nn.init.normal_(self.w_gate.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.normal_(self.w_up.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.normal_(self.w_down.weight, std=0.5 / math.sqrt(mlp_width))

        # Shared FiLM generator projecting z_e -> (gamma, beta) for gate, up, and output
        self.film_g = nn.Linear(latent_dim, 2 * mlp_width, bias=False)
        self.film_u = nn.Linear(latent_dim, 2 * mlp_width, bias=False)
        self.film_o = nn.Linear(latent_dim, 2 * hidden_dim, bias=False)

        nn.init.normal_(self.film_g.weight, std=0.01)
        nn.init.normal_(self.film_u.weight, std=0.01)
        nn.init.normal_(self.film_o.weight, std=0.01)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_batch_experts(self, x: torch.Tensor, exp_idx: torch.Tensor) -> torch.Tensor:
        """
        x: [T, H], exp_idx: [B_e]
        Returns: [B_e, T, H]
        """
        z_b = self.z[exp_idx]  # [B_e, d]
        # Shared projections once for all experts in the batch
        g_base = self.w_gate(x)  # [T, M]
        u_base = self.w_up(x)    # [T, M]

        fg = self.film_g(z_b)    # [B_e, 2M]
        gg, bg = fg.chunk(2, dim=-1)
        fu = self.film_u(z_b)    # [B_e, 2M]
        gu, bu = fu.chunk(2, dim=-1)
        fo = self.film_o(z_b)    # [B_e, 2H]
        go, bo = fo.chunk(2, dim=-1)

        # Broadcast [B_e, 1, M] with [1, T, M]
        g = F.silu(g_base.unsqueeze(0) * (1.0 + gg.unsqueeze(1)) + bg.unsqueeze(1))
        u = u_base.unsqueeze(0) * (1.0 + gu.unsqueeze(1)) + bu.unsqueeze(1)
        h = g * u  # [B_e, T, M]
        y = self.w_down(h)  # [B_e, T, H]
        y = y * (1.0 + go.unsqueeze(1)) + bo.unsqueeze(1)
        return y

    def forward_single_expert_decode(self, x: torch.Tensor, e_idx: int) -> torch.Tensor:
        """Batch=1 decode path for latency benchmarking: x [1, H] -> [1, H]."""
        z_e = self.z[e_idx]
        gg, bg = self.film_g(z_e).chunk(2, dim=-1)
        gu, bu = self.film_u(z_e).chunk(2, dim=-1)
        go, bo = self.film_o(z_e).chunk(2, dim=-1)
        g = F.silu(self.w_gate(x) * (1.0 + gg) + bg)
        u = self.w_up(x) * (1.0 + gu) + bu
        return self.w_down(g * u) * (1.0 + go) + bo


def train_direct_hypernet(
    X_cal: torch.Tensor,
    Y_cal: torch.Tensor,
    mlp_width: int,
    latent_dim: int,
    steps: int,
    device: torch.device,
) -> DirectOutputHyperNet:
    num_cold, T_cal, H = Y_cal.shape
    model = DirectOutputHyperNet(num_cold, H, mlp_width, latent_dim).to(device)
    base_lr = 1.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup = max(50, steps // 15)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    all_idx = torch.arange(num_cold, device=device)
    tok_batch = min(128, T_cal)
    exp_batch = 16

    model.train()
    for step in range(steps):
        e_idx = all_idx[torch.randperm(num_cold, device=device)[:exp_batch]]
        t_idx = torch.randint(0, T_cal, (tok_batch,), device=device)
        xb = X_cal[t_idx]
        yb = Y_cal[e_idx][:, t_idx, :]

        opt.zero_grad(set_to_none=True)
        pred = model.forward_batch_experts(xb, e_idx)
        loss = F.mse_loss(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def eval_direct_hypernet(model: DirectOutputHyperNet, X_ood: torch.Tensor) -> torch.Tensor:
    num_cold = model.num_cold
    T_ood, H = X_ood.shape
    out = torch.empty((num_cold, T_ood, H), device=X_ood.device, dtype=torch.float32)
    for start in range(0, num_cold, 16):
        end = min(start + 16, num_cold)
        idx = torch.arange(start, end, device=X_ood.device)
        out[start:end] = model.forward_batch_experts(X_ood, idx).float()
    return out


# ---------------------------------------------------------------------------
# 3. Method 2: Low-Rank Factor Hypernetwork G_theta(z_e) -> (W_g, W_u, W_d)
# ---------------------------------------------------------------------------

class LowRankFactorHyperNet(nn.Module):
    """
    Shared nonlinear MLP generator G_theta(z_e) -> rank-r SwiGLU weights:
      z_e [d_z] -> MLP -> coeff c_e [K]
      (W_gate_e, W_up_e, W_down_e) = sum_{k=1}^K c_{e,k} * Basis_k   (each [3, r, H])
    Then applies the synthesized rank-r SwiGLU expert:
      y_e(x) = (SiLU(x @ W_gate_e^T) * (x @ W_up_e^T)) @ W_down_e
    """

    def __init__(self, num_cold: int, hidden_dim: int, rank: int, num_basis: int, latent_dim: int = 128):
        super().__init__()
        self.num_cold = num_cold
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.num_basis = num_basis
        self.latent_dim = latent_dim

        self.z = nn.Parameter(torch.randn(num_cold, latent_dim) * 0.1)
        self.gen_mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, num_basis),
        )
        # Shared factor basis: [num_basis, 3, rank, hidden_dim]
        scale = 0.5 / math.sqrt(hidden_dim * num_basis)
        self.basis = nn.Parameter(torch.randn(num_basis, 3, rank, hidden_dim) * scale)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def synthesize_weights(self, exp_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (W_g, W_u, W_d) each [B_e, r, H]."""
        c = self.gen_mlp(self.z[exp_idx])  # [B_e, K]
        # [B_e, K] x [K, 3*r*H] -> [B_e, 3, r, H]
        flat = torch.matmul(c, self.basis.view(self.num_basis, -1))
        W = flat.view(-1, 3, self.rank, self.hidden_dim)
        return W[:, 0], W[:, 1], W[:, 2]

    def forward_batch_experts(self, x: torch.Tensor, exp_idx: torch.Tensor) -> torch.Tensor:
        """x: [T, H], exp_idx: [B_e] -> [B_e, T, H]."""
        wg, wu, wd = self.synthesize_weights(exp_idx)  # each [B_e, r, H]
        # g, u: [B_e, T, r]
        g = F.silu(torch.einsum("th,erh->etr", x, wg))
        u = torch.einsum("th,erh->etr", x, wu)
        h = g * u
        y = torch.einsum("etr,erh->eth", h, wd)
        return y

    def forward_single_expert_decode(self, x: torch.Tensor, e_idx: int) -> torch.Tensor:
        """Batch=1 decode path for latency benchmarking: x [1, H] -> [1, H]."""
        c = self.gen_mlp(self.z[e_idx : e_idx + 1])  # [1, K]
        W = torch.matmul(c, self.basis.view(self.num_basis, -1)).view(3, self.rank, self.hidden_dim)
        wg, wu, wd = W[0], W[1], W[2]
        h = F.silu(F.linear(x, wg)) * F.linear(x, wu)  # [1, r]
        return torch.matmul(h, wd)  # [1, H]


def train_factor_hypernet(
    X_cal: torch.Tensor,
    Y_cal: torch.Tensor,
    rank: int,
    num_basis: int,
    steps: int,
    device: torch.device,
) -> LowRankFactorHyperNet:
    num_cold, T_cal, H = Y_cal.shape
    model = LowRankFactorHyperNet(num_cold, H, rank=rank, num_basis=num_basis, latent_dim=128).to(device)
    base_lr = 1.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup = max(50, steps // 15)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    all_idx = torch.arange(num_cold, device=device)
    tok_batch = min(192, T_cal)
    exp_batch = 16

    model.train()
    for step in range(steps):
        e_idx = all_idx[torch.randperm(num_cold, device=device)[:exp_batch]]
        t_idx = torch.randint(0, T_cal, (tok_batch,), device=device)
        xb = X_cal[t_idx]
        yb = Y_cal[e_idx][:, t_idx, :]

        opt.zero_grad(set_to_none=True)
        pred = model.forward_batch_experts(xb, e_idx)
        loss = F.mse_loss(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def eval_factor_hypernet(model: LowRankFactorHyperNet, X_ood: torch.Tensor) -> torch.Tensor:
    num_cold = model.num_cold
    T_ood, H = X_ood.shape
    out = torch.empty((num_cold, T_ood, H), device=X_ood.device, dtype=torch.float32)
    for start in range(0, num_cold, 16):
        end = min(start + 16, num_cold)
        idx = torch.arange(start, end, device=X_ood.device)
        out[start:end] = model.forward_batch_experts(X_ood, idx).float()
    return out


# ---------------------------------------------------------------------------
# 4. Method 3: Baselines — Per-Expert Weight SVD & Activation-Aware SVD
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_per_expert_svd(
    X_cal: torch.Tensor,
    X_ood: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    cold_ids: List[int],
    ranks: List[int],
    device: torch.device,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """
    Computes both:
      - 'svd_weight': standard truncated SVD of (W_gate, W_up, W_down) per expert.
      - 'svd_act':    activation-aware whitened SVD (SVD-LLM style) using X_cal & H_cal.
    """
    T_ood, H = X_ood.shape
    num_cold = len(cold_ids)
    results = {
        "svd_weight": {r: torch.empty((num_cold, T_ood, H), device=device, dtype=torch.float32) for r in ranks},
        "svd_act": {r: torch.empty((num_cold, T_ood, H), device=device, dtype=torch.float32) for r in ranks},
    }

    # Shared input covariance whitening for W_gate and W_up
    Sigma_X = (X_cal.T @ X_cal) / X_cal.shape[0]
    ev_x, U_x = torch.linalg.eigh(Sigma_X)
    ev_x = ev_x.clamp(min=1e-6)
    Sx_half = U_x * torch.sqrt(ev_x).unsqueeze(0)
    Sx_inv_half = U_x * torch.rsqrt(ev_x).unsqueeze(0)

    def svd_approx(W: torch.Tensor, r: int) -> torch.Tensor:
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        return (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]

    for i, e in enumerate(cold_ids):
        wg = gate[e].to(device=device, dtype=torch.float32)  # [I, H]
        wu = up[e].to(device=device, dtype=torch.float32)    # [I, H]
        wd = down[e].to(device=device, dtype=torch.float32)  # [H, I]

        # Precompute SVDs once per expert
        Ug, Sg, Vhg = torch.linalg.svd(wg, full_matrices=False)
        Uu, Su, Vhu = torch.linalg.svd(wu, full_matrices=False)
        Ud, Sd, Vhd = torch.linalg.svd(wd, full_matrices=False)

        # Whitened SVDs for gate & up
        Ug_w, Sg_w, Vhg_w = torch.linalg.svd(wg @ Sx_half, full_matrices=False)
        Uu_w, Su_w, Vhu_w = torch.linalg.svd(wu @ Sx_half, full_matrices=False)

        # Intermediate activation covariance for down_proj
        H_cal = F.silu(X_cal @ wg.T) * (X_cal @ wu.T)  # [T_cal, I]
        Sigma_H = (H_cal.T @ H_cal) / H_cal.shape[0]
        ev_h, U_h = torch.linalg.eigh(Sigma_H)
        ev_h = ev_h.clamp(min=1e-6)
        Sh_half = U_h * torch.sqrt(ev_h).unsqueeze(0)
        Sh_inv_half = U_h * torch.rsqrt(ev_h).unsqueeze(0)
        Ud_w, Sd_w, Vhd_w = torch.linalg.svd(wd @ Sh_half, full_matrices=False)

        for r in ranks:
            # 1. Raw weight-space SVD
            wg_r = (Ug[:, :r] * Sg[:r].unsqueeze(0)) @ Vhg[:r, :]
            wu_r = (Uu[:, :r] * Su[:r].unsqueeze(0)) @ Vhu[:r, :]
            wd_r = (Ud[:, :r] * Sd[:r].unsqueeze(0)) @ Vhd[:r, :]
            results["svd_weight"][r][i] = (F.silu(X_ood @ wg_r.T) * (X_ood @ wu_r.T)) @ wd_r.T

            # 2. Activation-aware whitened SVD
            wg_a = ((Ug_w[:, :r] * Sg_w[:r].unsqueeze(0)) @ Vhg_w[:r, :]) @ Sx_inv_half.T
            wu_a = ((Uu_w[:, :r] * Su_w[:r].unsqueeze(0)) @ Vhu_w[:r, :]) @ Sx_inv_half.T
            wd_a = ((Ud_w[:, :r] * Sd_w[:r].unsqueeze(0)) @ Vhd_w[:r, :]) @ Sh_inv_half.T
            results["svd_act"][r][i] = (F.silu(X_ood @ wg_a.T) * (X_ood @ wu_a.T)) @ wd_a.T

    return results


# ---------------------------------------------------------------------------
# 5. Latency Benchmarking (RTX 4090 Empirical + RTX 5060 Ti / PCIe Analytical)
# ---------------------------------------------------------------------------

def benchmark_cuda_us(fn, warmup: int = 20, iters: int = 200) -> float:
    """Benchmarks pure GPU kernel execution time via CUDA Graph replay (zero Python/WDDM overhead)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    reps = max(1, iters // 20)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / (reps * 20)  # microseconds


def run_latency_benchmarks(
    H: int,
    I: int,
    direct_10x: DirectOutputHyperNet,
    factor_10x: LowRankFactorHyperNet,
    svd_rank_10x: int,
    device: torch.device,
):
    print(f"\n{'=' * 96}")
    print("LATENCY BENCHMARK: BATCH-1 DECODE FOR 1 COLD EXPERT MISS (RTX 4090 Measured vs 5060 Ti / PCIe)")
    print(f"{'=' * 96}")

    x1 = torch.randn(1, H, device=device, dtype=torch.bfloat16)

    # 1. Exact BF16 Expert (resident in VRAM)
    wg_bf16 = torch.randn(I, H, device=device, dtype=torch.bfloat16)
    wu_bf16 = torch.randn(I, H, device=device, dtype=torch.bfloat16)
    wd_bf16 = torch.randn(H, I, device=device, dtype=torch.bfloat16)
    t_bf16 = benchmark_cuda_us(lambda: F.linear(F.silu(F.linear(x1, wg_bf16)) * F.linear(x1, wu_bf16), wd_bf16))
    bytes_bf16 = 3 * I * H * 2

    # 2. Direct Output HyperNet (10x budget) in BF16
    direct_bf16 = direct_10x.to(dtype=torch.bfloat16)
    t_direct = benchmark_cuda_us(lambda: direct_bf16.forward_single_expert_decode(x1, 0))
    bytes_direct = direct_10x.param_count() * 2  # must read entire shared MLP per token!

    # 3. Low-Rank Factor HyperNet (10x budget) in BF16
    factor_bf16 = factor_10x.to(dtype=torch.bfloat16)
    t_factor = benchmark_cuda_us(lambda: factor_bf16.forward_single_expert_decode(x1, 0))
    bytes_factor = factor_10x.param_count() * 2  # must read entire shared basis to synthesize 1 expert!

    # 4. Per-Expert SVD (10x budget, rank=svd_rank_10x) in BF16
    r = svd_rank_10x
    Ug = torch.randn(I, r, device=device, dtype=torch.bfloat16)
    Vg = torch.randn(r, H, device=device, dtype=torch.bfloat16)
    Uu = torch.randn(I, r, device=device, dtype=torch.bfloat16)
    Vu = torch.randn(r, H, device=device, dtype=torch.bfloat16)
    Ud = torch.randn(H, r, device=device, dtype=torch.bfloat16)
    Vd = torch.randn(r, I, device=device, dtype=torch.bfloat16)
    t_svd = benchmark_cuda_us(
        lambda: F.linear(
            F.linear(
                F.silu(F.linear(F.linear(x1, Vg), Ug)) * F.linear(F.linear(x1, Vu), Uu),
                Vd,
            ),
            Ud,
        )
    )
    bytes_svd = 3 * r * (I + H) * 2  # reads ONLY 1/64 of the cold budget!

    # Analytical memory-bound estimates:
    # RTX 4090: 1008 GB/s VRAM | RTX 5060 Ti: 448 GB/s GDDR7 | PCIe Gen4 x8: ~12.5 GB/s effective H2D
    bw_4090 = 1008e9
    bw_5060ti = 448e9
    bw_pcie4x8 = 12.5e9

    bytes_uint3_expert = int(3 * I * H * 3.5 / 8)  # 2.06 MB (1.97 MiB)

    rows = [
        ("Exact BF16 Expert (VRAM)", bytes_bf16, t_bf16, bytes_bf16 / bw_5060ti * 1e6 + 15.0),
        ("Direct Output HyperNet (10x)", bytes_direct, t_direct, bytes_direct / bw_5060ti * 1e6 + 20.0),
        ("Low-Rank Factor HyperNet (10x)", bytes_factor, t_factor, bytes_factor / bw_5060ti * 1e6 + 20.0),
        (f"Per-Expert SVD r={r} (10x)", bytes_svd, t_svd, bytes_svd / bw_5060ti * 1e6 + 20.0),
        ("PCIe Gen4 x8 Stream (UINT3 3.5b)", bytes_uint3_expert, bytes_uint3_expert / bw_pcie4x8 * 1e6, bytes_uint3_expert / bw_pcie4x8 * 1e6),
        ("PCIe Gen4 x8 Stream (BF16)", bytes_bf16, bytes_bf16 / bw_pcie4x8 * 1e6, bytes_bf16 / bw_pcie4x8 * 1e6),
    ]

    print(
        f"  {'Method':<34} | {'Bytes Read/Miss':>15} | {'RTX 4090 (us)':>14} | {'Est. 5060 Ti (us)':>17}"
    )
    print("  " + "-" * 90)
    for name, b, t4090, t5060 in rows:
        print(f"  {name:<34} | {b / (1024**2):>12.2f} MiB | {t4090:>11.1f} us | {t5060:>14.1f} us")


# ---------------------------------------------------------------------------
# 6. Main Experiment Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--cache-dir", default="benchmarks/results/poc_cache")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 96)
    print("PoC #5: HYPERNETWORK / SHARED MLP GENERATOR FOR COLD MoE EXPERTS (Gap #5)")
    print(f"Model: {args.model} | Layer 1 Cold-64/128 Experts | Device: {torch.cuda.get_device_name(0)}")
    print("=" * 96)

    data = load_layer1_data(args.model, args.cache_dir, device)
    X_cal = data["X_cal"]
    X_ood = data["X_ood"]
    gate, up, down = data["gate"], data["up"], data["down"]
    cold_ids, hot_ids = data["cold_ids"], data["hot_ids"]

    E_cold = len(cold_ids)
    I, H = gate.shape[1], gate.shape[2]
    orig_params_cold = E_cold * 3 * I * H
    orig_bf16_mib = orig_params_cold * 2 / (1024 ** 2)
    orig_uint3_mib = orig_params_cold * (3.5 / 8.0) / (1024 ** 2)

    print(
        f"\n  Cold-64 Original Footprint: {orig_params_cold / 1e6:.2f}M params | "
        f"BF16 = {orig_bf16_mib:.2f} MiB | UINT3 (3.5 bpw) = {orig_uint3_mib:.2f} MiB"
    )

    t0 = time.time()
    Y_cal_cold = compute_teacher_outputs(X_cal, gate, up, down, cold_ids, device)
    Y_ood_cold = compute_teacher_outputs(X_ood, gate, up, down, cold_ids, device)
    Y_ood_hot = compute_teacher_outputs(X_ood, gate, up, down, hot_ids, device)
    print(f"  Precomputed exact teacher outputs in {time.time() - t0:.2f}s")

    # Zero-expert baseline (dropping cold-64 completely)
    zero_metrics = compute_layer_ood_metrics(
        torch.zeros_like(Y_ood_cold), Y_ood_cold, Y_ood_hot, cold_ids, hot_ids, data["top_w_ood"], data["top_idx_ood"]
    )
    print(
        f"  [Sanity] Dropping Cold-64 entirely -> Full Layer-1 OOD: "
        f"cos={zero_metrics['cos_layer']:.4f}, rel_L2={zero_metrics['rel_layer']:.4f}"
    )

    # Matched VRAM budgets (~20x, ~10x, ~5x smaller than BF16)
    #   orig_params_cold = 301.99M
    #   20x target ~ 15.1M | 10x target ~ 30.2M | 5x target ~ 60.4M
    budgets = [
        {"label": "20x", "direct_M": 2048, "direct_d": 256, "factor_r": 102, "factor_K": 24, "svd_r": 28},
        {"label": "10x", "direct_M": 4096, "direct_d": 256, "factor_r": 154, "factor_K": 32, "svd_r": 56},
        {"label": "5x",  "direct_M": 8192, "direct_d": 256, "factor_r": 308, "factor_K": 32, "svd_r": 112},
    ]

    # Run SVD baselines first (exact, deterministic)
    t_svd = time.time()
    svd_ranks = [b["svd_r"] for b in budgets]
    svd_outs = eval_per_expert_svd(X_cal, X_ood, gate, up, down, cold_ids, svd_ranks, device)
    print(f"  Computed Weight-SVD & Activation-Aware SVD baselines for r={svd_ranks} in {time.time() - t_svd:.2f}s")

    summary_rows = []
    saved_10x = {}

    for b in budgets:
        label = b["label"]
        print(f"\n--- Budget {label} vs BF16 ---")

        # 1. Direct Output Hypernetwork
        t1 = time.time()
        m_direct = train_direct_hypernet(X_cal, Y_cal_cold, b["direct_M"], b["direct_d"], args.steps, device)
        y_direct = eval_direct_hypernet(m_direct, X_ood)
        met_direct = compute_layer_ood_metrics(
            y_direct, Y_ood_cold, Y_ood_hot, cold_ids, hot_ids, data["top_w_ood"], data["top_idx_ood"]
        )
        p_direct = m_direct.param_count()
        print(
            f"  Direct Output HyperNet (M={b['direct_M']}, {p_direct/1e6:.2f}M, {time.time()-t1:.1f}s): "
            f"OOD_all cos={met_direct['cos_all']:.4f} rel={met_direct['rel_all']:.4f} | "
            f"routed cos={met_direct['cos_routed']:.4f} | L1 cos={met_direct['cos_layer']:.4f}"
        )
        summary_rows.append((label, f"Direct HyperNet (M={b['direct_M']})", p_direct, met_direct))

        # 2. Low-Rank Factor Hypernetwork
        t2 = time.time()
        m_factor = train_factor_hypernet(X_cal, Y_cal_cold, b["factor_r"], b["factor_K"], args.steps, device)
        y_factor = eval_factor_hypernet(m_factor, X_ood)
        met_factor = compute_layer_ood_metrics(
            y_factor, Y_ood_cold, Y_ood_hot, cold_ids, hot_ids, data["top_w_ood"], data["top_idx_ood"]
        )
        p_factor = m_factor.param_count()
        print(
            f"  Factor HyperNet (r={b['factor_r']}, K={b['factor_K']}, {p_factor/1e6:.2f}M, {time.time()-t2:.1f}s): "
            f"OOD_all cos={met_factor['cos_all']:.4f} rel={met_factor['rel_all']:.4f} | "
            f"routed cos={met_factor['cos_routed']:.4f} | L1 cos={met_factor['cos_layer']:.4f}"
        )
        summary_rows.append((label, f"Factor HyperNet (r={b['factor_r']},K={b['factor_K']})", p_factor, met_factor))

        # 3a. Per-Expert Weight SVD
        r_svd = b["svd_r"]
        p_svd = E_cold * 3 * r_svd * (I + H)
        met_svd_w = compute_layer_ood_metrics(
            svd_outs["svd_weight"][r_svd], Y_ood_cold, Y_ood_hot, cold_ids, hot_ids, data["top_w_ood"], data["top_idx_ood"]
        )
        print(
            f"  Per-Expert Weight SVD (r={r_svd}, {p_svd/1e6:.2f}M): "
            f"OOD_all cos={met_svd_w['cos_all']:.4f} rel={met_svd_w['rel_all']:.4f} | "
            f"routed cos={met_svd_w['cos_routed']:.4f} | L1 cos={met_svd_w['cos_layer']:.4f}"
        )
        summary_rows.append((label, f"Per-Expert Weight SVD (r={r_svd})", p_svd, met_svd_w))

        # 3b. Per-Expert Activation-Aware SVD
        met_svd_a = compute_layer_ood_metrics(
            svd_outs["svd_act"][r_svd], Y_ood_cold, Y_ood_hot, cold_ids, hot_ids, data["top_w_ood"], data["top_idx_ood"]
        )
        print(
            f"  Per-Expert Act-SVD    (r={r_svd}, {p_svd/1e6:.2f}M): "
            f"OOD_all cos={met_svd_a['cos_all']:.4f} rel={met_svd_a['rel_all']:.4f} | "
            f"routed cos={met_svd_a['cos_routed']:.4f} | L1 cos={met_svd_a['cos_layer']:.4f}"
        )
        summary_rows.append((label, f"Per-Expert Act-SVD (r={r_svd})", p_svd, met_svd_a))

        if label == "10x":
            saved_10x["direct"] = m_direct
            saved_10x["factor"] = m_factor
            saved_10x["svd_r"] = r_svd

    # Final comparison table
    print(f"\n{'=' * 130}")
    print("SUMMARY TABLE: COLD-64 FUNCTIONAL DISTILLATION ON STRICTLY DISJOINT UNSEEN OOD HIDDEN STATES")
    print(f"{'=' * 130}")
    print(
        f"  {'Budget':<6} | {'Method':<28} | {'VRAM (BF16)':>11} | {'vs BF16':>7} | {'vs U3':>6} | "
        f"{'OOD Cos':>7} | {'Tok Cos':>7} | {'OOD RelL2':>9} | {'Routed Cos':>10} | {'L1 TokCos':>9}"
    )
    print("  " + "-" * 126)
    for label, name, params, met in summary_rows:
        vram_mib = params * 2 / (1024 ** 2)
        ratio_bf16 = orig_bf16_mib / vram_mib
        ratio_u3 = orig_uint3_mib / vram_mib
        print(
            f"  {label:<6} | {name:<28} | {vram_mib:>8.2f} MiB | {ratio_bf16:>6.2f}x | {ratio_u3:>5.2f}x | "
            f"{met['cos_all']:>7.4f} | {met['cos_tok_mean']:>7.4f} | {met['rel_all']:>9.4f} | "
            f"{met['cos_routed']:>10.4f} | {met['cos_layer_tok']:>9.4f}"
        )

    run_latency_benchmarks(H, I, saved_10x["direct"], saved_10x["factor"], saved_10x["svd_r"], device)


if __name__ == "__main__":
    main()
