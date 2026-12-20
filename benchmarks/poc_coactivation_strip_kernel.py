"""
PoC #3: Co-Activation Strip Permutation (Zero-Loss Exact Reordering)
====================================================================
Tests whether offline co-activation clustering of each expert's 768 SwiGLU channels
into contiguous 16-channel strips (using ONLY `X_cal`) closes the gap between
per-channel oracle (`cos=0.9996`) and 16-channel strip selection (`cos=0.9974`)
AND improves zero-training `sketch_r16`/`sketch_r32` accuracy on STRICTLY UNSEEN OOD text.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.poc_nonquant_compression import fetch_tensors_from_hf
from benchmarks.poc_activation_space_moe import (
    get_disjoint_token_ids,
    rms_norm,
    run_qwen3_attn,
    run_qwen3_moe_layer,
    run_test_2b_predictive_strips,
)


def compute_coactivation_strip_perm(
    X_cal: torch.Tensor,  # [T_cal, H]
    wg: torch.Tensor,     # [I, H]
    wu: torch.Tensor,     # [I, H]
    wd: torch.Tensor,     # [H, I]
    strip_size: int = 16,
) -> torch.Tensor:
    """
    Reorders the I intermediate channels into I//strip_size contiguous strips so neurons
    that co-fire with high magnitude on `X_cal` sit in the same 16-channel strip.
    100% mathematically exact (SwiGLU permutation symmetry).
    """
    I = wg.shape[0]
    with torch.no_grad():
        h = (F.silu(X_cal @ wg.T) * (X_cal @ wu.T)).abs()  # [T_cal, I]
        wd_norm = torch.linalg.norm(wd, dim=0)             # [I]
        contrib = h * wd_norm.unsqueeze(0)                 # [T_cal, I]
        energy = contrib.pow(2).sum(dim=0)                 # [I]

        # Normalized co-activation vectors [I, T_cal]
        V = contrib.T                                      # [I, T_cal]
        V = V / torch.linalg.norm(V, dim=1, keepdim=True).clamp(min=1e-8)
        sim = V @ V.T                                      # [I, I] cosine co-activation

        # Greedy strip packing: pick highest-energy unused neuron + its (strip_size-1)
        # strongest co-activated neighbors.
        used = torch.zeros(I, dtype=torch.bool, device=wg.device)
        order = torch.empty(I, dtype=torch.long, device=wg.device)
        pos = 0
        n_strips = I // strip_size
        for _ in range(n_strips):
            e_masked = torch.where(used, torch.tensor(-1.0, device=wg.device), energy)
            seed = int(torch.argmax(e_masked).item())
            used[seed] = True
            order[pos] = seed
            pos += 1
            if strip_size > 1:
                s_row = torch.where(used, torch.tensor(-2.0, device=wg.device), sim[seed])
                nbrs = torch.topk(s_row, k=strip_size - 1).indices
                used[nbrs] = True
                order[pos : pos + strip_size - 1] = nbrs
                pos += strip_size - 1
        return order


def main():
    model = "Qwen/Qwen3-30B-A3B"
    device = torch.device("cuda")
    cache_dir = Path("benchmarks/results/poc_cache") / model.replace("/", "__")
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

    cal_ids, ood_ids = get_disjoint_token_ids(model, cache_dir)
    tensors = fetch_tensors_from_hf(model, req_names, cache_dir)

    def forward_to_L1(ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            embed = tensors["model.embed_tokens.weight"]
            x = embed[ids.squeeze(0)].unsqueeze(0).to(device)
            x = run_qwen3_attn(x, tensors, 0, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            x = run_qwen3_moe_layer(x, tensors, 0, num_experts, top_k, eps)
            x = run_qwen3_attn(x, tensors, 1, num_heads, num_kv_heads, head_dim, rope_theta, eps)
            return rms_norm(x, tensors["model.layers.1.post_attention_layernorm.weight"].to(device), eps).squeeze(0)

    X_cal = forward_to_L1(cal_ids)
    X_ood = forward_to_L1(ood_ids)

    gate = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] for e in range(num_experts)])
    up = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] for e in range(num_experts)])
    down = torch.stack([tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)])
    router_w = tensors["model.layers.1.mlp.gate.weight"]

    print(">>> BEFORE CO-ACTIVATION STRIP PERMUTATION (Raw Checkpoint Order):")
    run_test_2b_predictive_strips(X_cal, X_ood, router_w, gate, up, down, device, top_k_experts=top_k, strip_size=16)

    # Permute all 128 experts offline using ONLY X_cal (zero OOD leakage!)
    t0 = time.time()
    Xc_f = X_cal.float()
    gate_p = torch.empty_like(gate)
    up_p = torch.empty_like(up)
    down_p = torch.empty_like(down)
    for e in range(num_experts):
        wg = gate[e].to(device=device, dtype=torch.float32)
        wu = up[e].to(device=device, dtype=torch.float32)
        wd = down[e].to(device=device, dtype=torch.float32)
        perm = compute_coactivation_strip_perm(Xc_f, wg, wu, wd, strip_size=16).cpu()
        gate_p[e] = gate[e, perm]
        up_p[e] = up[e, perm]
        down_p[e] = down[e, :, perm]
    print(f"\n>>> Permuted all {num_experts} experts by co-activation in {time.time()-t0:.2f}s (100% lossless exact)")
    print(">>> AFTER CO-ACTIVATION STRIP PERMUTATION (Evaluated on Unseen OOD Text):")
    run_test_2b_predictive_strips(X_cal, X_ood, router_w, gate_p, up_p, down_p, device, top_k_experts=top_k, strip_size=16)


if __name__ == "__main__":
    main()
