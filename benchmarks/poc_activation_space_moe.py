"""
PoC #2: Activation-Space Compression & Predictive Sub-Expert Channel-Strip Sparsity
===================================================================================
Since PoC #1 proved that modern fine-grained MoE experts (Qwen3-30B-A3B) are ~99.2%
orthogonal in raw weight space, PoC #2 tests whether **activation space** unlocks
non-quantization VRAM & bandwidth savings on REAL hidden-state activations:

  Step 0: Runs an exact Layer-0 + Layer-1-Attention forward pass of `Qwen/Qwen3-30B-A3B`
          on ~1,024 real tokens (English prose + Python code + Math reasoning, split
          768 calibration / 256 held-out test) to obtain authentic Layer-1 MoE inputs `X_L1`
          and real top-8 router assignments.

  Test 2A — Activation-Weighted Shared Basis (Input-Covariance Whitened MoE Subspace):
          Measures effective rank & compression ratio of W_e in the *active input cone*
          (X_cal @ W_e^T) vs. raw weight space, and evaluates held-out reconstruction error.

  Test 2B — Predictive Sub-Expert Channel-Strip Sparsity (Gap #6):
          1. Oracle ceiling: how much SwiGLU expert output energy lives in the top
             12.5%, 25%, 37.5%, 50% of intermediate channels (and 16-channel memory strips)?
          2. Zero-training Low-Rank Gate Sketch predictor (rank-16 & rank-32 SVD of W_gate,
             only ~2-4% of expert size!) weighted by ||W_down[:, j]||_2 to predict active
             channel strips *before* loading/decompressing W_gate, W_up, W_down.
          3. Reports held-out relative L2 error, cosine similarity, and effective VRAM /
             bandwidth reduction.

Usage:
  python benchmarks/poc_activation_space_moe.py --fetch-only
  python benchmarks/poc_activation_space_moe.py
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.poc_nonquant_compression import fetch_tensors_from_hf, hf_resolve_url, http_get_bytes


# ---------------------------------------------------------------------------
# 1. Exact Qwen3-MoE Layer-0 + Layer-1-Attention Forward (to get real X_L1)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float = 1_000_000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [1, n_heads, T, head_dim]
    T, D = q.shape[2], q.shape[3]
    device = q.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, D/2]
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def rot(t):
        t1, t2 = t[..., : D // 2], t[..., D // 2 :]
        return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)

    return rot(q), rot(k)


def run_qwen3_attn(
    x: torch.Tensor,
    tensors: Dict[str, torch.Tensor],
    layer_idx: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    eps: float,
) -> torch.Tensor:
    p = f"model.layers.{layer_idx}"
    device = x.device
    B, T, H = x.shape

    h = rms_norm(x, tensors[f"{p}.input_layernorm.weight"].to(device), eps)
    q = F.linear(h, tensors[f"{p}.self_attn.q_proj.weight"].to(device))
    k = F.linear(h, tensors[f"{p}.self_attn.k_proj.weight"].to(device))
    v = F.linear(h, tensors[f"{p}.self_attn.v_proj.weight"].to(device))

    q = q.view(B, T, num_heads, head_dim)
    k = k.view(B, T, num_kv_heads, head_dim)
    v = v.view(B, T, num_kv_heads, head_dim)

    # Qwen3 applies per-head QK RMSNorm
    q = rms_norm(q, tensors[f"{p}.self_attn.q_norm.weight"].to(device), eps)
    k = rms_norm(k, tensors[f"{p}.self_attn.k_norm.weight"].to(device), eps)

    q = q.transpose(1, 2)  # [B, nh, T, hd]
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = apply_rope(q, k, theta=rope_theta)

    # GQA repeat
    rep = num_heads // num_kv_heads
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, num_heads * head_dim)
    out = F.linear(attn_out, tensors[f"{p}.self_attn.o_proj.weight"].to(device))
    return x + out


def run_qwen3_moe_layer(
    x: torch.Tensor,
    tensors: Dict[str, torch.Tensor],
    layer_idx: int,
    num_experts: int,
    top_k: int,
    eps: float,
) -> torch.Tensor:
    p = f"model.layers.{layer_idx}"
    device = x.device
    B, T, H = x.shape
    h = rms_norm(x, tensors[f"{p}.post_attention_layernorm.weight"].to(device), eps).view(-1, H)

    router_logits = F.linear(h.float(), tensors[f"{p}.mlp.gate.weight"].to(device, torch.float32))
    probs = F.softmax(router_logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)  # Qwen3 norm_topk_prob=True

    out = torch.zeros_like(h, dtype=torch.float32)
    for e in range(num_experts):
        mask = (top_idx == e)
        if not mask.any():
            continue
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        xe = h[tok_ids]
        wg = tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"].to(device)
        wu = tensors[f"{p}.mlp.experts.{e}.up_proj.weight"].to(device)
        wd = tensors[f"{p}.mlp.experts.{e}.down_proj.weight"].to(device)
        ye = F.linear(F.silu(F.linear(xe, wg)) * F.linear(xe, wu), wd).float()
        w_e = top_w[tok_ids, slot_ids].unsqueeze(-1)
        out.index_add_(0, tok_ids, ye * w_e)

    return x + out.to(x.dtype).view(B, T, H)


SAMPLE_TEXT = """
The architecture of modern Mixture-of-Experts language models relies on conditional computation
to scale parameter counts into the hundreds of billions while keeping per-token FLOPs constant.
However, deploying these models on consumer GPUs with 16 GB to 24 GB of VRAM hits a severe memory
capacity wall. Unlike CPUs, which transparently virtualize memory through an MMU and TLB, naive
GPU inference requires either aggressive quantization or slow PCIe offloading.

def dijkstra(graph, start):
    import heapq
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

Theorem (Spectral Decay of Activated Subspaces): Let X in R^{T x d} denote the hidden-state
activations entering a Transformer MLP block after RMSNorm. Although the weight matrices W_e
across experts e = 1..E are nearly isotropic and full-rank in Euclidean weight space, the
empirical covariance Sigma_X = (1/T) X^T X exhibits rapid power-law eigenvalue decay.
Consequently, the effective action W_e X lies in a much lower-dimensional cone, and post-SiLU
gating drives 70% to 90% of intermediate neurons near zero for any individual token.

class PagedTensorCache:
    def __init__(self, capacity_slots: int, page_bytes: int):
        self.capacity = capacity_slots
        self.page_bytes = page_bytes
        self.lru = {}
        self.hits = 0
        self.misses = 0

    def lookup(self, key: int) -> bool:
        if key in self.lru:
            self.hits += 1
            self.lru[key] = self.hits + self.misses
            return True
        self.misses += 1
        if len(self.lru) >= self.capacity:
            victim = min(self.lru, key=self.lru.get)
            del self.lru[victim]
        self.lru[key] = self.hits + self.misses
        return False

Problem: A train leaves Station A at 8:00 AM traveling at 72 km/h. Another train leaves Station B,
which is 360 km away, at 9:00 AM traveling toward Station A at 88 km/h. At what time do they meet?
Solution: By 9:00 AM, the first train has already covered 72 km, leaving 288 km between them.
Their combined closing speed is 72 + 88 = 160 km/h. Time to meet after 9:00 AM is 288 / 160 = 1.8 hours,
which is 1 hour and 48 minutes. Therefore, they meet at 10:48 AM.
"""


def get_disjoint_token_ids(repo_id: str, cache_dir: Path, token: str = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns two 100% disjoint token sequences: calibration (~800 tok) and unseen OOD test (~300 tok)."""
    tok_path = cache_dir / "tokenizer.json"
    if not tok_path.exists():
        raw = http_get_bytes(hf_resolve_url(repo_id, "tokenizer.json"), token=token)
        tok_path.write_bytes(raw)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))

    cal_text = SAMPLE_TEXT + """
In distributed databases, consensus protocols such as Raft and Paxos guarantee linearizability
across replicated state machines even in the presence of network partitions and crash failures.
Each node maintains a persistent write-ahead log indexed by monotonic term numbers. When a leader
receives a client write, it appends the entry locally, broadcasts AppendEntries RPCs to followers,
and commits once a strict majority acknowledges durability.

def quickselect(arr, k):
    if len(arr) == 1:
        return arr[0]
    pivot = arr[len(arr) // 2]
    lows = [x for x in arr if x < pivot]
    highs = [x for x in arr if x > pivot]
    pivots = [x for x in arr if x == pivot]
    if k < len(lows):
        return quickselect(lows, k)
    elif k < len(lows) + len(pivots):
        return pivots[0]
    else:
        return quickselect(highs, k - len(lows) - len(pivots))

Fourier analysis decomposes periodic and non-periodic signals into orthogonal sinusoidal basis
functions. The Fast Fourier Transform reduces discrete transform complexity from O(N^2) to
O(N log N) via recursive divide-and-conquer butterfly stages, enabling real-time spectral filtering,
convolution via pointwise multiplication, and OFDM wireless modulation.
"""

    ood_text = """
Mitochondrial oxidative phosphorylation couples electron transport across the inner membrane
complexes I through IV to proton translocation into the intermembrane space. The resulting
electrochemical gradient drives ATP synthase rotary catalysis, synthesizing roughly thirty
molecules of adenosine triphosphate per oxidized glucose molecule.

fn parse_header(buf: &[u8]) -> Result<(u32, u16), &'static str> {
    if buf.len() < 6 {
        return Err("buffer too short");
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let flags = u16::from_le_bytes([buf[4], buf[5]]);
    Ok((magic, flags))
}

{"tool_call": {"name": "search_inventory", "arguments": {"warehouse": "Denver-04", "sku": "AX-9921", "min_qty": 12}}}

During the late fifteenth century, Venetian glassmakers on the island of Murano perfected
cristallo, a remarkably clear soda-lime glass decolorized with manganese dioxide. Strict guild
regulations forbade artisans from emigrating under penalty of severe legal sanction.
"""
    cal_ids = tok.encode(cal_text).ids
    ood_ids = tok.encode(ood_text).ids
    return (
        torch.tensor(cal_ids, dtype=torch.long).unsqueeze(0),
        torch.tensor(ood_ids, dtype=torch.long).unsqueeze(0),
    )


# ---------------------------------------------------------------------------
# 2. Test 2A: Activation-Weighted Shared Basis vs. Raw Weight Space
# ---------------------------------------------------------------------------

def run_test_2a_activation_subspace(
    X_cal: torch.Tensor,   # [T_cal, H]
    X_test: torch.Tensor,  # [T_test, H]
    gate: torch.Tensor,    # [E, I, H]
    device: torch.device,
):
    print(f"\n{'=' * 84}")
    print("TEST 2A: ACTIVATION-SPACE VS. WEIGHT-SPACE SUBSPACE RANK (Layer 1, 128 Experts)")
    print(f"{'=' * 84}")

    Xc = X_cal.to(device=device, dtype=torch.float32)
    Xt = X_test.to(device=device, dtype=torch.float32)
    E, I, H = gate.shape

    # 1. Input activation covariance spectrum Sigma_X
    s_x = torch.linalg.svdvals(Xc)
    e_x = (s_x ** 2)
    cum_x = torch.cumsum(e_x, 0) / e_x.sum()
    p_x = (e_x / e_x.sum()).clamp(min=1e-12)
    eff_rank_x = float(torch.exp(-torch.sum(p_x * torch.log(p_x))).item())
    k90_x = int((cum_x >= 0.90).nonzero()[0].item()) + 1
    k95_x = int((cum_x >= 0.95).nonzero()[0].item()) + 1
    k99_x = int((cum_x >= 0.99).nonzero()[0].item()) + 1
    print(
        f"  Input X_L1 spectrum (dim={H}, T={Xc.shape[0]}): "
        f"eff_rank={eff_rank_x:.1f}/{H} | k90={k90_x}, k95={k95_x}, k99={k99_x}"
    )

    # 2. Cross-expert Gram matrix in ACTIVATION OUTPUT SPACE: Y_e = X_cal @ W_gate[e]^T
    #    Gram_act[e1, e2] = <Y_e1, Y_e2>_F = tr(W_e1 Sigma_X W_e2^T)
    Sigma = (Xc.T @ Xc) / Xc.shape[0]  # [H, H]
    # Compute whitened sqrt: U S^(1/2)
    eigvals_s, eigvecs_s = torch.linalg.eigh(Sigma)
    eigvals_s = eigvals_s.clamp(min=0.0)
    S_half = eigvecs_s * torch.sqrt(eigvals_s).unsqueeze(0)  # [H, H], S_half @ S_half^T = Sigma

    # Project each expert into whitened space: W_tilde[e] = W_gate[e] @ S_half
    W_g = gate.to(device=device, dtype=torch.float32)  # [E, I, H]
    W_tilde = torch.einsum("eih,hk->eik", W_g, S_half)  # [E, I, H]
    Wt_flat = W_tilde.reshape(E, I * H)
    G_act = Wt_flat @ Wt_flat.T  # [E, E]
    ev_act = torch.linalg.eigvalsh(G_act).clamp(min=0.0).flip(0)
    cum_act = torch.cumsum(ev_act, 0) / ev_act.sum()
    p_act = (ev_act / ev_act.sum()).clamp(min=1e-12)
    eff_rank_act = float(torch.exp(-torch.sum(p_act * torch.log(p_act))).item())
    k90_act = int((cum_act >= 0.90).nonzero()[0].item()) + 1
    k95_act = int((cum_act >= 0.95).nonzero()[0].item()) + 1
    print(
        f"  Cross-Expert Activation-Weighted Space (W_e @ Sigma_X^0.5): "
        f"eff_rank={eff_rank_act:.1f}/{E} (vs 127.3 raw weight!) | "
        f"top1={cum_act[0]*100:.1f}%, top16={cum_act[15]*100:.1f}%, k90={k90_act}, k95={k95_act}"
    )

    # 3. Per-expert input-side low-rank truncation using Sigma_X principal directions!
    #    If X_L1 lives in top-r principal directions V_r (shared across ALL 128 experts!),
    #    we only need W_e @ V_r ([I, r] instead of [I, H]) -> exact compression ratio = r / H!
    print("\n  Shared Input-Cone Projection (All 128 Experts share ONE [H, r] basis V_r):")
    V_full = eigvecs_s.flip(1)  # top eigenvectors of Sigma_X first: [H, H]
    # Test on 16 experts on HELD-OUT X_test
    W_sample = W_g[:16]  # [16, I, H]
    Y_true = torch.einsum("th,eih->eti", Xt, W_sample)
    norm_true = torch.linalg.norm(Y_true)
    for frac in (0.125, 0.25, 0.375, 0.50, 0.75):
        r = int(H * frac)
        Vr = V_full[:, :r]  # [H, r]
        # Compressed expert: W_comp = W @ Vr ([E, I, r]); runtime: (Xt @ Vr) @ W_comp^T
        Xt_proj = (Xt @ Vr) @ Vr.T  # mathematically identical to (Xt @ Vr) @ (W @ Vr)^T
        Y_hat = torch.einsum("th,eih->eti", Xt_proj, W_sample)
        rel_err = float(torch.linalg.norm(Y_hat - Y_true) / norm_true)
        cos = float(F.cosine_similarity(Y_hat.reshape(-1), Y_true.reshape(-1), dim=0))
        print(
            f"    Keep r={r:4d}/{H} ({frac*100:4.1f}% params, -{(1-frac)*100:4.1f}% VRAM): "
            f"held-out rel_err={rel_err:.4f} | cos_sim={cos:.5f}"
        )


# ---------------------------------------------------------------------------
# 3. Test 2B: Predictive Sub-Expert Channel-Strip Sparsity (Gap #6)
# ---------------------------------------------------------------------------

def run_test_2b_predictive_strips(
    X_cal: torch.Tensor,
    X_test: torch.Tensor,
    router_w: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    device: torch.device,
    top_k_experts: int = 8,
    strip_size: int = 16,
):
    print(f"\n{'=' * 84}")
    print(f"TEST 2B: PREDICTIVE SUB-EXPERT CHANNEL-STRIP SPARSITY (strip_size={strip_size}, top-{top_k_experts} routed)")
    print(f"{'=' * 84}")

    E, I, H = gate.shape
    num_strips = I // strip_size
    Xt = X_test.to(device=device, dtype=torch.float32)  # [T_test, H]
    Xc = X_cal.to(device=device, dtype=torch.float32)

    # Real Layer-1 router assignments on held-out test tokens
    logits = F.linear(Xt, router_w.to(device=device, dtype=torch.float32))
    probs = F.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=top_k_experts, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    # Collect exact expert outputs & per-strip contributions on held-out tokens
    # Precompute tiny low-rank SVD sketches of W_gate for each active expert
    # Sketch cost: rank r -> (I*r + r*H) vs (3*I*H) total expert params
    # For I=768, H=2048: r=16 is (768*16 + 16*2048)/(3*768*2048) = 0.95% of expert size!
    #                     r=32 is 1.91% of expert size!
    #                     r=64 is 3.82% of expert size!
    active_experts = sorted(set(top_idx.cpu().tolist()[0]))  # check all routed experts
    active_experts = sorted(torch.unique(top_idx).cpu().tolist())
    print(f"  Active experts on {Xt.shape[0]} held-out tokens: {len(active_experts)}/{E}")

    # Evaluate full layer MoE output (combining top-8 experts per token!)
    keep_fracs = [0.125, 0.25, 0.375, 0.50]
    methods = ["oracle_chan", "oracle_strip", "sketch_r16", "sketch_r32", "sketch_r64"]
    y_true_layer = torch.zeros_like(Xt)
    y_hat_layer = {m: {f: torch.zeros_like(Xt) for f in keep_fracs} for m in methods}

    # Track post-SiLU sparsity stats
    near_zero_fracs = []
    # Precompute input covariance sqrt for activation-aware SVD sketch (SVD-LLM style!)
    Sigma = (Xc.T @ Xc) / Xc.shape[0]
    ev, U_s = torch.linalg.eigh(Sigma)
    ev = ev.clamp(min=1e-6)
    S_half = U_s * torch.sqrt(ev).unsqueeze(0)
    S_inv_half = U_s * torch.rsqrt(ev).unsqueeze(0)

    for e in active_experts:
        mask = (top_idx == e)
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        xe = Xt[tok_ids]  # [n_tok, H]
        w_route = top_w[tok_ids, slot_ids].unsqueeze(-1)  # [n_tok, 1]

        wg = gate[e].to(device=device, dtype=torch.float32)  # [I, H]
        wu = up[e].to(device=device, dtype=torch.float32)    # [I, H]
        wd = down[e].to(device=device, dtype=torch.float32)  # [H, I]

        g_act = F.silu(xe @ wg.T)      # [n_tok, I]
        u_act = xe @ wu.T              # [n_tok, I]
        h_act = g_act * u_act          # [n_tok, I]
        y_exact = h_act @ wd.T         # [n_tok, H]
        y_true_layer.index_add_(0, tok_ids, y_exact * w_route)

        # Measure per-channel contribution magnitude: |h_act| * ||wd[:, j]||_2
        wd_col_norm = torch.linalg.norm(wd, dim=0)  # [I]
        contrib = h_act.abs() * wd_col_norm.unsqueeze(0)  # [n_tok, I]
        # Fraction of channels contributing <1% of max channel
        near_zero_fracs.append(float((contrib < 0.05 * contrib.max(dim=-1, keepdim=True).values).float().mean().item()))

        # Strip-level oracle score: sum of squared contributions per 16-channel strip
        contrib_strip = contrib.view(-1, num_strips, strip_size).pow(2).sum(dim=-1)  # [n_tok, num_strips]

        # Build activation-aware low-rank SVD sketches of W_gate (W_gate @ S_half)
        # Note: W_gate @ S_half = U @ diag(S) @ V^T  =>  W_gate ≈ U_r @ (diag(S_r) @ V_r^T @ S_inv_half^T)
        wg_w = wg @ S_half
        U_g, S_g, Vh_g = torch.linalg.svd(wg_w, full_matrices=False)

        sketches = {}
        for r_name, r in [("sketch_r16", 16), ("sketch_r32", 32), ("sketch_r64", 64)]:
            B_r = (S_g[:r].unsqueeze(1) * Vh_g[:r, :]) @ S_inv_half.T  # [r, H]
            A_r = U_g[:, :r]                                            # [I, r]
            # Predicted gate pre-activation: (xe @ B_r^T) @ A_r^T
            g_pred = F.silu((xe @ B_r.T) @ A_r.T)
            # Score each 16-channel strip by predicted |SiLU(gate)| * ||W_down_col||_2
            s_pred = (g_pred.abs() * wd_col_norm.unsqueeze(0)).view(-1, num_strips, strip_size).pow(2).sum(dim=-1)
            sketches[r_name] = s_pred

        for frac in keep_fracs:
            k_chan = max(1, int(I * frac))
            k_strip = max(1, int(num_strips * frac))

            # 1. Oracle per-channel
            _, idx_c = torch.topk(contrib, k=k_chan, dim=-1)
            m_c = torch.zeros_like(h_act)
            m_c.scatter_(1, idx_c, 1.0)
            y_hat_layer["oracle_chan"][frac].index_add_(0, tok_ids, ((h_act * m_c) @ wd.T) * w_route)

            # 2. Oracle per-strip (16-channel contiguous blocks)
            _, idx_s = torch.topk(contrib_strip, k=k_strip, dim=-1)
            m_s = torch.zeros((xe.shape[0], num_strips), device=device)
            m_s.scatter_(1, idx_s, 1.0)
            m_s_full = m_s.unsqueeze(-1).expand(-1, -1, strip_size).reshape(-1, I)
            y_hat_layer["oracle_strip"][frac].index_add_(0, tok_ids, ((h_act * m_s_full) @ wd.T) * w_route)

            # 3. Low-rank sketch predictors (predict strips BEFORE loading W_gate/W_up/W_down!)
            for r_name in ("sketch_r16", "sketch_r32", "sketch_r64"):
                _, idx_p = torch.topk(sketches[r_name], k=k_strip, dim=-1)
                m_p = torch.zeros((xe.shape[0], num_strips), device=device)
                m_p.scatter_(1, idx_p, 1.0)
                m_p_full = m_p.unsqueeze(-1).expand(-1, -1, strip_size).reshape(-1, I)
                y_hat_layer[r_name][frac].index_add_(0, tok_ids, ((h_act * m_p_full) @ wd.T) * w_route)

    print(f"  Avg fraction of SwiGLU channels <5% of peak contribution: {np.mean(near_zero_fracs)*100:.1f}%\n")
    norm_true = torch.linalg.norm(y_true_layer)

    header = f"  {'Method':<16} | {'Overhead':<8} | " + " | ".join(f"Keep {f*100:4.1f}% (rel / cos)" for f in keep_fracs)
    print(header)
    print("  " + "-" * (len(header) - 2))
    overheads = {
        "oracle_chan": "oracle",
        "oracle_strip": "oracle",
        "sketch_r16": "+0.95%",
        "sketch_r32": "+1.91%",
        "sketch_r64": "+3.82%",
    }
    for m in methods:
        cells = []
        for f in keep_fracs:
            yh = y_hat_layer[m][f]
            rel = float(torch.linalg.norm(yh - y_true_layer) / norm_true)
            cos = float(F.cosine_similarity(yh.reshape(-1), y_true_layer.reshape(-1), dim=0))
            cells.append(f"{rel:.3f} / {cos:.4f}")
        print(f"  {m:<16} | {overheads[m]:<8} | " + " | ".join(f"{c:<22}" for c in cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--cache-dir", default="benchmarks/results/poc_cache")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token = os.environ.get("HF_TOKEN")
    cache_dir = Path(args.cache_dir) / args.model.replace("/", "__")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Fetch config.json + tokenizer.json
    cfg_path = cache_dir / "config.json"
    if not cfg_path.exists():
        cfg_path.write_bytes(http_get_bytes(hf_resolve_url(args.model, "config.json"), token=token))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    num_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // num_heads)
    rope_theta = cfg.get("rope_theta", 1_000_000.0)
    eps = cfg.get("rms_norm_eps", 1e-6)

    # Tensors needed: embed_tokens + Layer 0 (full) + Layer 1 (attn + norms + router) + Layer 1 experts (already cached!)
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

    if args.fetch_only:
        get_disjoint_token_ids(args.model, cache_dir, token=token)
        fetch_tensors_from_hf(args.model, req_names, cache_dir, token=token)
        print("Fetch complete.")
        return

    print(f"PoC #2 (STRICTLY DISJOINT OOD): Activation-Space & Predictive Sub-Expert Strip Sparsity")
    print(f"Model: {args.model} | Device: {device}")
    cal_ids, ood_ids = get_disjoint_token_ids(args.model, cache_dir, token=token)
    tensors = fetch_tensors_from_hf(args.model, req_names, cache_dir, token=token)

    def forward_to_L1(ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            embed = tensors["model.embed_tokens.weight"]
            x = embed[ids.squeeze(0)].unsqueeze(0).to(device)
            x = run_qwen3_attn(x, tensors, 0, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            x = run_qwen3_moe_layer(x, tensors, 0, num_experts, top_k, eps)
            x = run_qwen3_attn(x, tensors, 1, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            return rms_norm(x, tensors["model.layers.1.post_attention_layernorm.weight"].to(device), eps).squeeze(0)

    t0 = time.time()
    X_cal = forward_to_L1(cal_ids)
    X_test = forward_to_L1(ood_ids)
    print(f"  Computed exact L1 MoE activations: X_cal={tuple(X_cal.shape)}, X_ood={tuple(X_test.shape)} in {time.time()-t0:.2f}s")

    gate = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] for e in range(num_experts)])
    up = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] for e in range(num_experts)])
    down = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)])
    router_w = tensors["model.layers.1.mlp.gate.weight"]

    run_test_2a_activation_subspace(X_cal, X_test, gate, device)
    run_test_2b_predictive_strips(X_cal, X_test, router_w, gate, up, down, device, top_k_experts=top_k, strip_size=16)


if __name__ == "__main__":
    main()
