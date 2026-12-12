"""End-to-end verification & GPU benchmark suite for TensorMMU's bleeding-edge upgrades:

1. Lossless Stochastic Speculative Verification (`temp > 0`, `top_p`, `top_k`, `repetition_penalty`)
2. GPU Vocabulary Grammar Bitmasking (`json_object` + strict `json_schema` PDA + NVRTC `[M, V]` kernel)
3. Hardware L2 SRAM Persistence (`49.5 MiB` `CU_ACCESS_PROPERTY_PERSISTING` + `ld.global.cs` MoE streaming)
4. `vAttention` Zero-Recapture CUDA VMM KV Slabs + In-Register `RHT32-INT4` Walsh-Hadamard KV Cache
5. `W4A8-dp4a` & `W3A8-dp4a` Multi-Token Speculative MoE Decode Kernels (`M = 1, 2, 4, 8`)
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.cuda_graph_decode import (
    configure_l2_persisting_window,
    reset_l2_persisting_window,
    static_kv_write_and_gqa_decode_cuda,
    write_kv_pair_int4_wht_cuda,
)
from runtime.grammar_bitmask import (
    JsonGrammarTracker,
    apply_vocab_bitmask_cuda,
    get_or_build_json_vocab_index,
    is_complete_json_pda_state,
    sample_single_token_with_bitmask,
    verify_stochastic_speculative_step,
)
from runtime.moe_tlb_kernels import (
    ContiguousExpertPageLayout,
    MoETLBLayerLauncher,
    WINAExpertPageLayout,
    launch_repack_u4_page_to_wina_q3_cuda,
)
from runtime.nvrtc_utils import compile_nvrtc_binary
from runtime.vmm_kv_cache import CuVMMHeadedSlab, query_cuda_vmm_support


def _bench_cuda_graph(fn, warmup: int = 25, iters: int = 200) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def bench_1_stochastic_speculation(device: torch.device) -> Dict[str, Any]:
    print("\n[1/5] Lossless Stochastic Speculative Verification (Leviathan/Chen Exact Residual)")
    torch.manual_seed(1234)
    V_small = 16
    raw_logits = torch.randn((V_small,), dtype=torch.float32, device=device) * 1.35
    temp, top_p, top_k, rep_pen = 0.75, 0.88, 6, 1.15
    seen_prefix = [1, 3, 5]
    eos_set = {V_small - 1}

    # Exact target distribution via single-token sampler (including repetition_penalty!)
    n_trials = 12000
    counts_ar = torch.zeros((V_small,), dtype=torch.long, device=device)
    for _ in range(n_trials):
        tok = sample_single_token_with_bitmask(
            raw_logits,
            seen_ids=seen_prefix,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep_pen,
        )
        counts_ar[tok] += 1
    p_emp_ar = (counts_ar.float() / n_trials).cpu()

    # Speculative verification under mixed 75% accurate + 25% adversarial wrong drafts at position 0
    counts_spec = torch.zeros((V_small,), dtype=torch.long, device=device)
    accepted_sum = 0
    K = 5
    logits_block = raw_logits.unsqueeze(0).expand(K + 1, V_small).contiguous()
    top1_tok = int(torch.argmax(raw_logits[:-1]).item())  # non-EOS top token
    for i in range(n_trials):
        d0 = top1_tok if (i % 4 != 0) else (i % (V_small - 1))
        draft = [d0] + [top1_tok] * (K - 1)
        _n_acc, emitted_vis, valid_kv_added, hit_eos = verify_stochastic_speculative_step(
            logits_block,
            draft,
            seq_ids=seen_prefix,
            eos_ids=eos_set,
            max_remaining_tokens=32,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep_pen,
        )
        tok0 = (V_small - 1) if (not emitted_vis and hit_eos) else emitted_vis[0]
        counts_spec[tok0] += 1
        accepted_sum += valid_kv_added

    p_emp_spec = (counts_spec.float() / n_trials).cpu()
    tv_dist = 0.5 * float(torch.abs(p_emp_ar - p_emp_spec).sum().item())
    avg_tok_per_step = accepted_sum / float(n_trials)

    # Measure full 248K-vocab M=8 GPU verification latency
    V_qwen4 = 248320
    big_logits = torch.randn((8, V_qwen4), dtype=torch.bfloat16, device=device)
    draft_7 = [10, 20, 30, 40, 50, 60, 70]
    eos_big = {V_qwen4 - 1}
    for _ in range(10):
        verify_stochastic_speculative_step(
            big_logits, draft_7, seq_ids=seen_prefix, eos_ids=eos_big,
            max_remaining_tokens=64, temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.1,
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        verify_stochastic_speculative_step(
            big_logits, draft_7, seq_ids=seen_prefix, eos_ids=eos_big,
            max_remaining_tokens=64, temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.1,
        )
    torch.cuda.synchronize()
    verify_us = (time.perf_counter() - t0) * 1e6 / iters

    print(f"  -> Empirical TV distance vs AR ({n_trials} samples, rep_pen={rep_pen}): {tv_dist:.5f} (assert < 0.015)")
    print(f"  -> Mean emitted tokens/step (K=5): {avg_tok_per_step:.2f} tok/step")
    print(f"  -> 248K-vocab M=8 GPU stochastic verify latency: {verify_us:.1f} us")
    assert tv_dist < 0.015, f"Stochastic speculative distribution drift too high: TV={tv_dist}"
    return {"tv_distance": tv_dist, "avg_tok_per_step": avg_tok_per_step, "verify_248k_m8_us": verify_us}


class _Synthetic248KTokenizer:
    """248,320-token synthetic BPE tokenizer containing valid JSON tokens + adversarial broken tokens."""

    def __init__(self, vocab_size: int = 248320) -> None:
        self.vocab_size = vocab_size
        base = [
            "{", "}", "[", "]", ":", ",", ": ", ", ", "\"", " ", "\n", "  ",
            "\"tool\"", "\"args\"", "\"confidence\"", "\"read_file\"", "\"run_test\"", "\"edit_file\"",
            "\"path\"", "\"line\"", "tool", "args", "confidence", "read_file", "run_test", "edit_file",
            "src/main.py", "tests/test_vm.py", "\\\"quoted\\\"", "\\n",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "42", "99", "100",
            "true", "false", "null",
            # Adversarial / malformed JSON tokens that MUST be blocked by the PDA bitmask:
            "{bad:", "[1,,2]", ",,", "::", "\"unterminated\n", "\"bad\tctrl\"", "\"extra_key\"",
            "\"forbidden_tool\"", "NaN", "Infinity", "undefined", "};", "/*", "//",
        ]
        self._pieces: List[str] = list(base)
        # Pad remaining tokens to 248,320 with realistic identifier/word tokens
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_/"
        while len(self._pieces) < vocab_size:
            idx = len(self._pieces)
            c0 = alphabet[idx % len(alphabet)]
            c1 = alphabet[(idx // 64) % len(alphabet)]
            self._pieces.append(f"{c0}{c1}")
        self.eos_token_id = vocab_size - 1
        self._pieces[self.eos_token_id] = ""

    def __len__(self) -> int:
        return self.vocab_size

    def convert_ids_to_tokens(self, idx: int) -> str:
        return self._pieces[idx]

    def decode(self, ids: List[int], **kwargs: Any) -> str:
        return "".join(self._pieces[i] for i in ids if 0 <= i < self.vocab_size and i != self.eos_token_id)

    def batch_decode(self, batch_ids: List[List[int]], **kwargs: Any) -> List[str]:
        p = self._pieces
        eos = self.eos_token_id
        v = self.vocab_size
        return ["".join(p[i] for i in seq if 0 <= i < v and i != eos) for seq in batch_ids]


def bench_2_gpu_grammar_bitmask(device: torch.device) -> Dict[str, Any]:
    print("\n[2/5] GPU Vocabulary Grammar Bitmasking (RFC 8259 + json_schema PDA + NVRTC Kernel)")
    V = 248320
    tok = _Synthetic248KTokenizer(V)
    eos_set = {tok.eos_token_id}
    t_idx0 = time.perf_counter()
    _ = get_or_build_json_vocab_index(tok, eos_ids=eos_set, vocab_size=V)
    index_build_ms = (time.perf_counter() - t_idx0) * 1e3

    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["read_file", "run_test", "edit_file"]},
            "args": {"type": "array", "items": {"type": "integer"}},
            "confidence": {"type": "integer"},
        },
        "required": ["tool", "args", "confidence"],
        "additionalProperties": False,
    }
    resp_fmt = {"type": "json_schema", "json_schema": {"name": "tool_call", "strict": True, "schema": schema}}

    # Benchmark NVRTC [8, 248320] BF16 bitmask kernel via CUDAGraph
    logits_m8 = torch.randn((8, V), dtype=torch.bfloat16, device=device)
    bm_m8 = torch.randint(-2**31, 2**31 - 1, (8, (V + 31) // 32), dtype=torch.int32, device=device)
    bm_m8[:, 0] |= 1
    kernel_ms = _bench_cuda_graph(lambda: apply_vocab_bitmask_cuda(logits_m8, bm_m8), warmup=30, iters=500)
    kernel_us = kernel_ms * 1e3

    # Run 100 adversarial high-temperature stochastic speculative generations constrained by json_schema
    torch.manual_seed(99)
    n_sequences = 100
    valid_count = 0
    for _seq_i in range(n_sequences):
        tracker = JsonGrammarTracker.from_openai_response_format(resp_fmt, tok, eos_ids=eos_set, vocab_size=V)
        assert tracker is not None
        out_ids: List[int] = []
        for _step in range(250):
            if tracker.state[0] == "DONE":
                break
            logits = torch.full((V,), -20.0, dtype=torch.float32, device=device)
            # Give strong positive logits to adversarial/malformed tokens (indices 46..60) AND valid tokens (0..45)
            logits[:62] = torch.randn((62,), device=device) * 2.0 + 4.0
            # Bias closing brackets & dampen infinite whitespace/digits after 20 tokens so random walks terminate cleanly
            if len(out_ids) > 20:
                logits[1] += 4.5   # "}"
                logits[3] += 4.5   # "]"
                logits[9:12] -= 3.0  # whitespace tokens
            if is_complete_json_pda_state(tracker.state):
                logits[tok.eos_token_id] = 15.0
            else:
                logits[tok.eos_token_id] = 4.0  # adversarial premature EOS attempt (must be blocked by bitmask!)
            bm_gpu = tracker.current_bitmask_gpu(device).unsqueeze(0)
            nxt = sample_single_token_with_bitmask(
                logits,
                seen_ids=out_ids,
                temperature=0.95,
                top_p=0.98,
                top_k=0,
                bitmask_gpu=bm_gpu,
                vocab_size=V,
            )
            ok = tracker.accept_token(nxt)
            assert ok, f"Sampled token {nxt} ({tok.decode([nxt])!r}) rejected by PDA!"
            if nxt == tok.eos_token_id:
                break
            out_ids.append(nxt)

        text = tok.decode(out_ids)
        obj = json.loads(text)
        assert set(obj.keys()) == {"tool", "args", "confidence"}, f"Schema keys mismatch: {obj}"
        assert obj["tool"] in ("read_file", "run_test", "edit_file"), f"Enum mismatch: {obj}"
        assert isinstance(obj["args"], list) and all(isinstance(x, int) and not isinstance(x, bool) for x in obj["args"])
        assert isinstance(obj["confidence"], int) and not isinstance(obj["confidence"], bool)
        valid_count += 1

    print(f"  -> 248K-vocab index build time: {index_build_ms:.1f} ms")
    print(f"  -> NVRTC [8, 248320] BF16 vocab bitmask kernel latency: {kernel_us:.2f} us")
    print(f"  -> Adversarial json_schema validity: {valid_count}/{n_sequences} (100.0%)")
    assert valid_count == n_sequences
    return {
        "vocab_size": V,
        "nvrtc_bitmask_m8_us": kernel_us,
        "schema_valid_pct": 100.0 * valid_count / n_sequences,
    }


_L2_BENCH_CU = r"""
extern "C" __global__ void gdn_state_update_and_moe_sweep_kernel(
    float* __restrict__ rec_slab,          // [N_rec_floats] (~48 MiB hot recurrent state)
    const unsigned int* __restrict__ moe,  // [N_moe_u32]    (~192 MiB cold streaming MoE pages)
    float* __restrict__ sink,
    int n_rec_vec4,
    int n_moe_vec4,
    int use_cs_streaming
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. Streaming MoE weight sweep (`192 MiB` > `72 MiB` L2 -> completely evicts L2 without `.cs` + persistence!)
    unsigned int acc_u = 0U;
    const uint4* moe4 = reinterpret_cast<const uint4*>(moe);
    if (use_cs_streaming) {
        for (int i = tid; i < n_moe_vec4; i += stride) {
            uint4 v;
            asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(moe4 + i));
            acc_u ^= (v.x + v.y + v.z + v.w);
        }
    } else {
        for (int i = tid; i < n_moe_vec4; i += stride) {
            uint4 v = moe4[i];
            acc_u ^= (v.x + v.y + v.z + v.w);
        }
    }

    // 2. GatedDeltaNet recurrent state read-modify-write (`48 MiB`, fits inside 49.5 MiB L2 persisting window!)
    float4* rec4 = reinterpret_cast<float4*>(rec_slab);
    const float eps = (float)(acc_u & 3U) * 1e-7f;
    for (int i = tid; i < n_rec_vec4; i += stride) {
        float4 r = rec4[i];
        r.x = r.x * 0.9999f + eps;
        r.y = r.y * 0.9999f + eps;
        r.z = r.z * 0.9999f + eps;
        r.w = r.w * 0.9999f + eps;
        rec4[i] = r;
    }
    if (tid == 0 && acc_u == 0xFFFFFFFFU) {
        *sink = (float)acc_u;
    }
}
"""


def bench_3_hardware_l2_persistence(device: torch.device) -> Dict[str, Any]:
    print("\n[3/5] Hardware L2 SRAM Persistence (49.5 MiB Persisting Window + ld.global.cs MoE Loads)")
    from torch.cuda._utils import _cuda_load_module

    dev_idx = 0 if device.index is None else int(device.index)
    mod_bin, libcuda = compile_nvrtc_binary(dev_idx, _L2_BENCH_CU, b"l2_bench.cu")
    kd = _cuda_load_module(mod_bin, ["gdn_state_update_and_moe_sweep_kernel"])
    kfunc = kd["gdn_state_update_and_moe_sweep_kernel"].func

    # 48 MiB recurrent GatedDeltaNet state + 192 MiB MoE expert pages swept per decode step
    rec_bytes = 48 * 1024 * 1024
    moe_bytes = 192 * 1024 * 1024
    rec_slab = torch.ones((rec_bytes // 4,), dtype=torch.float32, device=device)
    moe_pages = torch.randint(0, 1000, (moe_bytes // 4,), dtype=torch.int32, device=device)
    sink = torch.zeros((1,), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)
    n_rec_v4 = ctypes.c_int(rec_bytes // 16)
    n_moe_v4 = ctypes.c_int(moe_bytes // 16)
    p_rec = ctypes.c_void_p(rec_slab.data_ptr())
    p_moe = ctypes.c_void_p(moe_pages.data_ptr())
    p_sink = ctypes.c_void_p(sink.data_ptr())
    c_cs = ctypes.c_int(0)

    args = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_rec), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_moe), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sink), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(n_rec_v4), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(n_moe_v4), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_cs), ctypes.c_void_p),
    )

    def run_mode(enable_persist: bool) -> float:
        with torch.cuda.stream(stream):
            if enable_persist:
                pinned_b = configure_l2_persisting_window(device, rec_slab, stream)
                assert pinned_b > 0, "Expected non-zero L2 persisting window on RTX 4090!"
                c_cs.value = 1
            else:
                reset_l2_persisting_window(device, stream)
                c_cs.value = 0
            for _ in range(15):
                libcuda.cuLaunchKernel(kfunc, 256, 1, 1, 256, 1, 1, 0, stream._as_parameter_, args, None)
            stream.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            iters = 120
            ev0.record(stream)
            for _ in range(iters):
                libcuda.cuLaunchKernel(kfunc, 256, 1, 1, 256, 1, 1, 0, stream._as_parameter_, args, None)
            ev1.record(stream)
            stream.synchronize()
            return float(ev0.elapsed_time(ev1)) / float(iters)

    ms_base = run_mode(False)
    ms_l2 = run_mode(True)
    reset_l2_persisting_window(device, stream)
    speedup = ms_base / max(ms_l2, 1e-6)
    eff_bw_gbs = ((rec_bytes * 2 + moe_bytes) / 1e9) / (ms_l2 * 1e-3)
    print(f"  -> Baseline (normal cached MoE + unpinned 48 MiB GDN state): {ms_base:.3f} ms/step")
    print(f"  -> L2-Pinned GDN (48 MiB SRAM) + ld.global.cs MoE streaming: {ms_l2:.3f} ms/step ({speedup:.2f}x, {eff_bw_gbs:.0f} GB/s effective!)")
    return {"baseline_ms": ms_base, "l2_persisted_ms": ms_l2, "speedup": speedup, "effective_gbs": eff_bw_gbs}


def bench_4_vmm_and_rht32_int4_kv(device: torch.device) -> Dict[str, Any]:
    print("\n[4/5] vAttention Zero-Recapture CUDA VMM + In-Register RHT32-INT4 KV Cache")
    ok_vmm, gran = query_cuda_vmm_support(device)
    assert ok_vmm, f"Expected CUDA VMM support on RTX 4090 (gran={gran})"

    # Qwen4-35B-A3B full-attention geometry: 10 layers, H_q=16, H_kv=2, D=256
    H_q, H_kv, D = 16, 2, 256
    n_attn_layers = 10
    virt_seq = 131072

    # Allocate VMM slabs for RHT32-INT4 K/V packed + scales
    k_slab = CuVMMHeadedSlab(device, H_kv, virt_seq, D // 2, torch.uint8)
    v_slab = CuVMMHeadedSlab(device, H_kv, virt_seq, D // 2, torch.uint8)
    ks_slab = CuVMMHeadedSlab(device, H_kv, virt_seq, D // 32, torch.bfloat16)
    vs_slab = CuVMMHeadedSlab(device, H_kv, virt_seq, D // 32, torch.bfloat16)
    for s in (k_slab, v_slab, ks_slab, vs_slab):
        s.ensure_mapped_tokens(4096)

    ptr_before = k_slab.tensor.data_ptr()
    phys_4k_mib = (
        k_slab.mapped_physical_bytes + v_slab.mapped_physical_bytes
        + ks_slab.mapped_physical_bytes + vs_slab.mapped_physical_bytes
    ) / (1024**2)

    # Outlier KV quality test (32,768 tokens with realistic massive RoPE/sink channel outliers!)
    for s in (k_slab, v_slab, ks_slab, vs_slab):
        s.ensure_mapped_tokens(32768)
    assert k_slab.tensor.data_ptr() == ptr_before, "VMM base VA pointer changed on physical grow!"
    phys_32k_mib = (
        k_slab.mapped_physical_bytes + v_slab.mapped_physical_bytes
        + ks_slab.mapped_physical_bytes + vs_slab.mapped_physical_bytes
    ) / (1024**2)

    torch.manual_seed(2026)
    seq_len = 32768
    k_bf16 = (torch.randn((1, H_kv, seq_len, D), device=device) * 0.5).to(torch.bfloat16)
    v_bf16 = (torch.randn((1, H_kv, seq_len, D), device=device) * 0.5).to(torch.bfloat16)
    # Inject realistic per-token massive outlier channels in K and V (e.g. RoPE/attention-sink spikes)
    k_bf16[:, :, :, 0] = (torch.randn((1, H_kv, seq_len), device=device) * 9.0).to(torch.bfloat16)
    k_bf16[:, :, :, 64] = (torch.randn((1, H_kv, seq_len), device=device) * 7.5).to(torch.bfloat16)
    v_bf16[:, :, :, 3] = (torch.randn((1, H_kv, seq_len), device=device) * 8.0).to(torch.bfloat16)

    q_step = (torch.randn((1, H_q, 1, D), device=device) * 0.5).to(torch.bfloat16)
    k_step = k_bf16[:, :, -1:, :].contiguous()
    v_step = v_bf16[:, :, -1:, :].contiguous()
    past_len_i32 = torch.tensor([seq_len - 1], dtype=torch.int32, device=device)
    sm_scale = 1.0 / math.sqrt(D)

    # Write prefix [0 .. seq_len - 2] into VMM RHT32-INT4 slab
    write_kv_pair_int4_wht_cuda(
        k_bf16[:, :, :-1, :], v_bf16[:, :, :-1, :],
        k_slab.tensor, v_slab.tensor, ks_slab.tensor, vs_slab.tensor,
        start_pos=0,
    )

    out_bf16_ref = static_kv_write_and_gqa_decode_cuda(q_step, k_step, v_step, k_bf16, v_bf16, past_len_i32, sm_scale)
    out_int4_wht = static_kv_write_and_gqa_decode_cuda(
        q_step, k_step, v_step, k_slab.tensor, v_slab.tensor, past_len_i32, sm_scale,
        k_scale=ks_slab.tensor, v_scale=vs_slab.tensor,
    )
    torch.cuda.synchronize()
    cos_rht32 = F.cosine_similarity(out_bf16_ref.float().flatten(), out_int4_wht.float().flatten(), dim=0).item()

    # Naive per-32-group INT4 baseline on same outlier K/V
    def _naive_q4(x: torch.Tensor) -> torch.Tensor:
        xg = x.float().view(1, H_kv, seq_len, D // 32, 32)
        sc = xg.abs().amax(dim=-1, keepdim=True) / 7.5
        q = torch.clamp(torch.round(xg / sc.clamp_min(1e-8) + 7.5), 0, 15)
        return ((q - 7.5) * sc).view_as(x).to(torch.bfloat16)

    kn, vn = _naive_q4(k_bf16), _naive_q4(v_bf16)
    out_naive = static_kv_write_and_gqa_decode_cuda(q_step, kn[:, :, -1:, :].contiguous(), vn[:, :, -1:, :].contiguous(), kn, vn, past_len_i32, sm_scale)
    torch.cuda.synchronize()
    cos_naive = F.cosine_similarity(out_bf16_ref.float().flatten(), out_naive.float().flatten(), dim=0).item()
    del kn, vn

    # Real 10-layer Qwen4-35B-A3B 32K-context GDDR6X streaming benchmark (640 MiB BF16 vs 325 MiB INT8 vs 180 MiB INT4 > 72 MiB L2!)
    k_bf_list = [k_bf16] + [torch.empty_like(k_bf16) for _ in range(n_attn_layers - 1)]
    v_bf_list = [v_bf16] + [torch.empty_like(v_bf16) for _ in range(n_attn_layers - 1)]
    ms_bf16_10l = _bench_cuda_graph(
        lambda: [static_kv_write_and_gqa_decode_cuda(q_step, k_step, v_step, k_bf_list[l], v_bf_list[l], past_len_i32, sm_scale) for l in range(n_attn_layers)],
        iters=100,
    )
    del k_bf_list, v_bf_list

    k_i8_list = [torch.zeros((1, H_kv, seq_len, D), dtype=torch.int8, device=device) for _ in range(n_attn_layers)]
    v_i8_list = [torch.zeros((1, H_kv, seq_len, D), dtype=torch.int8, device=device) for _ in range(n_attn_layers)]
    ks_i8_list = [torch.ones((1, H_kv, seq_len), dtype=torch.float32, device=device) for _ in range(n_attn_layers)]
    vs_i8_list = [torch.ones((1, H_kv, seq_len), dtype=torch.float32, device=device) for _ in range(n_attn_layers)]
    ms_int8_10l = _bench_cuda_graph(
        lambda: [static_kv_write_and_gqa_decode_cuda(q_step, k_step, v_step, k_i8_list[l], v_i8_list[l], past_len_i32, sm_scale, k_scale=ks_i8_list[l], v_scale=vs_i8_list[l]) for l in range(n_attn_layers)],
        iters=100,
    )
    del k_i8_list, v_i8_list, ks_i8_list, vs_i8_list

    k_i4_list = [k_slab.tensor] + [torch.zeros((1, H_kv, seq_len, D // 2), dtype=torch.uint8, device=device) for _ in range(n_attn_layers - 1)]
    v_i4_list = [v_slab.tensor] + [torch.zeros((1, H_kv, seq_len, D // 2), dtype=torch.uint8, device=device) for _ in range(n_attn_layers - 1)]
    ks_i4_list = [ks_slab.tensor] + [torch.ones((1, H_kv, seq_len, D // 32), dtype=torch.bfloat16, device=device) for _ in range(n_attn_layers - 1)]
    vs_i4_list = [vs_slab.tensor] + [torch.ones((1, H_kv, seq_len, D // 32), dtype=torch.bfloat16, device=device) for _ in range(n_attn_layers - 1)]
    ms_int4_10l = _bench_cuda_graph(
        lambda: [static_kv_write_and_gqa_decode_cuda(q_step, k_step, v_step, k_i4_list[l], v_i4_list[l], past_len_i32, sm_scale, k_scale=ks_i4_list[l], v_scale=vs_i4_list[l]) for l in range(n_attn_layers)],
        iters=100,
    )
    del k_i4_list, v_i4_list, ks_i4_list, vs_i4_list

    # Verify zero-recapture VMM grow to 64K AFTER CUDAGraph capture & trim back to 4K!
    g_vmm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_vmm):
        out_graph = static_kv_write_and_gqa_decode_cuda(
            q_step, k_step, v_step, k_slab.tensor, v_slab.tensor, past_len_i32, sm_scale,
            k_scale=ks_slab.tensor, v_scale=vs_slab.tensor,
        )
    for s in (k_slab, v_slab, ks_slab, vs_slab):
        s.ensure_mapped_tokens(65536)
    assert k_slab.tensor.data_ptr() == ptr_before
    g_vmm.replay()
    torch.cuda.synchronize()
    assert float((out_graph.float() - out_int4_wht.float()).abs().max().item()) == 0.0
    for s in (k_slab, v_slab, ks_slab, vs_slab):
        s.trim_to_tokens(0)
    phys_trimmed_mib = (
        k_slab.mapped_physical_bytes + v_slab.mapped_physical_bytes
        + ks_slab.mapped_physical_bytes + vs_slab.mapped_physical_bytes
    ) / (1024**2)

    # Per-1K-token KV VRAM across 10 Qwen4-35B full-attention layers
    bf16_mib_per_1k = (n_attn_layers * 2 * H_kv * 1024 * D * 2) / (1024**2)
    int8_mib_per_1k = (n_attn_layers * 2 * H_kv * 1024 * (D + 4)) / (1024**2)
    int4_mib_per_1k = (n_attn_layers * 2 * H_kv * 1024 * (D // 2 + (D // 32) * 2)) / (1024**2)

    err_ratio = (1.0 - cos_naive) / max(1.0 - cos_rht32, 1e-9)
    print(f"  -> Qwen4-35B KV VRAM / 1K tokens: BF16={bf16_mib_per_1k:.2f} MiB | INT8={int8_mib_per_1k:.2f} MiB | RHT32-INT4={int4_mib_per_1k:.2f} MiB ({bf16_mib_per_1k/int4_mib_per_1k:.2f}x smaller!)")
    print(f"  -> 32K-Context 10-Layer GQA Latency: BF16={ms_bf16_10l:.3f} ms | INT8={ms_int8_10l:.3f} ms | RHT32-INT4={ms_int4_10l:.3f} ms ({ms_bf16_10l/ms_int4_10l:.2f}x faster!)")
    print(f"  -> 32K Outlier-KV Cosine Sim: RHT32-INT4={cos_rht32:.6f} vs Naive-INT4={cos_naive:.6f} ({err_ratio:.1f}x error reduction!)")
    print(f"  -> VMM Physical Slab Lifecycle (1 layer): 4K={phys_4k_mib:.1f} MiB -> 32K={phys_32k_mib:.1f} MiB -> 64K (0 recaptures!) -> Trim={phys_trimmed_mib:.1f} MiB")

    for s in (k_slab, v_slab, ks_slab, vs_slab):
        s.release()
    assert cos_rht32 > 0.995 and (1.0 - cos_rht32) * 5.0 < (1.0 - cos_naive)
    return {
        "bf16_mib_1k": bf16_mib_per_1k,
        "int8_mib_1k": int8_mib_per_1k,
        "rht32_int4_mib_1k": int4_mib_per_1k,
        "ms_32k_bf16_10l": ms_bf16_10l,
        "ms_32k_int8_10l": ms_int8_10l,
        "ms_32k_int4_10l": ms_int4_10l,
        "cos_rht32_int4": cos_rht32,
        "cos_naive_int4": cos_naive,
    }


def bench_5_dp4a_moe_decode(device: torch.device) -> Dict[str, Any]:
    print("\n[5/5] W4A8-dp4a & W3A8-dp4a Multi-Token Speculative MoE Decode (40-Layer Qwen4-35B-A3B)")
    torch.manual_seed(42)
    d_model, d_ffn, num_experts, top_k = 2048, 512, 256, 8
    lay = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64)
    wlay3 = WINAExpertPageLayout.compute(d_model, d_ffn, bits=3)

    n_slots = 48
    tlb_u4 = torch.zeros((n_slots, lay.page_bytes), dtype=torch.uint8, device=device)
    for s in range(n_slots):
        tlb_u4[s, lay.off_gu_q4 : lay.off_gu_q4 + lay.bytes_gu_q4] = torch.randint(0, 256, (lay.bytes_gu_q4,), dtype=torch.uint8, device=device)
        tlb_u4[s, lay.off_dn_q4 : lay.off_dn_q4 + lay.bytes_dn_q4] = torch.randint(0, 256, (lay.bytes_dn_q4,), dtype=torch.uint8, device=device)
        gu_mn = (torch.randn((2 * d_ffn * lay.n_groups_d,), device=device) * 0.02 - 0.08).to(torch.bfloat16)
        gu_sc = (torch.rand((2 * d_ffn * lay.n_groups_d,), device=device) * 0.01 + 0.005).to(torch.bfloat16)
        dn_mn = (torch.randn((d_model * lay.n_groups_i,), device=device) * 0.02 - 0.08).to(torch.bfloat16)
        dn_sc = (torch.rand((d_model * lay.n_groups_i,), device=device) * 0.01 + 0.005).to(torch.bfloat16)
        tlb_u4[s, lay.off_gu_wmin : lay.off_gu_wmin + lay.bytes_gu_wmin].copy_(gu_mn.view(torch.uint8))
        tlb_u4[s, lay.off_gu_scale : lay.off_gu_scale + lay.bytes_gu_scale].copy_(gu_sc.view(torch.uint8))
        tlb_u4[s, lay.off_dn_wmin : lay.off_dn_wmin + lay.bytes_dn_wmin].copy_(dn_mn.view(torch.uint8))
        tlb_u4[s, lay.off_dn_scale : lay.off_dn_scale + lay.bytes_dn_scale].copy_(dn_sc.view(torch.uint8))

    tlb_q3 = torch.zeros((n_slots, wlay3.page_bytes), dtype=torch.uint8, device=device)
    for s in range(n_slots):
        launch_repack_u4_page_to_wina_q3_cuda(tlb_u4[s], tlb_q3[s], lay, wlay3)
    torch.cuda.synchronize()

    exp_to_slot = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    exp_to_slot[:n_slots] = torch.arange(n_slots, dtype=torch.int32, device=device)

    launcher_u4 = MoETLBLayerLauncher(device, num_experts, lay, act_kind=2, wina_layout=wlay3)
    launcher_q3 = MoETLBLayerLauncher(device, num_experts, lay, act_kind=2, wina_layout=wlay3)

    results = {}
    for M in (1, 2, 4, 8, 12, 16):
        x = (torch.randn((M, d_model), device=device) * 0.8).to(torch.bfloat16)
        scores = torch.randn((M, 24), device=device)
        topk_vals, topk_idx = torch.topk(scores, k=top_k, dim=-1)
        topk_w = torch.softmax(topk_vals, dim=-1).to(torch.float32)
        topk_idx = topk_idx.to(torch.int64)

        out_u4_ref = torch.empty_like(x)
        out_u4_dp4a = torch.empty_like(x)
        launcher_u4.dp4a_enabled = False
        launcher_u4.launch(x, topk_idx, topk_w, tlb_u4, exp_to_slot, out_u4_ref)
        launcher_u4.dp4a_enabled = True
        launcher_u4.dp4a_min_m = 1
        launcher_u4.launch(x, topk_idx, topk_w, tlb_u4, exp_to_slot, out_u4_dp4a)
        cos_u4 = F.cosine_similarity(out_u4_ref.float().flatten(), out_u4_dp4a.float().flatten(), dim=0).item()

        out_q3_ref = torch.empty_like(x)
        out_q3_dp4a = torch.empty_like(x)
        launcher_q3.dp4a_enabled = False
        launcher_q3.launch(x, topk_idx, topk_w, tlb_q3, exp_to_slot, out_q3_ref, l1_is_wina_q3=True)
        launcher_q3.dp4a_enabled = True
        launcher_q3.dp4a_min_m = 1
        launcher_q3.launch(x, topk_idx, topk_w, tlb_q3, exp_to_slot, out_q3_dp4a, l1_is_wina_q3=True)
        cos_q3 = F.cosine_similarity(out_q3_ref.float().flatten(), out_q3_dp4a.float().flatten(), dim=0).item()

        launcher_u4.dp4a_enabled = False
        t_u4_simt = _bench_cuda_graph(lambda: [launcher_u4.launch(x, topk_idx, topk_w, tlb_u4, exp_to_slot, out_u4_ref) for _ in range(40)], iters=200)
        launcher_u4.dp4a_enabled = True
        t_u4_dp4a = _bench_cuda_graph(lambda: [launcher_u4.launch(x, topk_idx, topk_w, tlb_u4, exp_to_slot, out_u4_dp4a) for _ in range(40)], iters=200)

        launcher_q3.dp4a_enabled = False
        t_q3_simt = _bench_cuda_graph(lambda: [launcher_q3.launch(x, topk_idx, topk_w, tlb_q3, exp_to_slot, out_q3_ref, l1_is_wina_q3=True) for _ in range(40)], iters=200)
        launcher_q3.dp4a_enabled = True
        t_q3_dp4a = _bench_cuda_graph(lambda: [launcher_q3.launch(x, topk_idx, topk_w, tlb_q3, exp_to_slot, out_q3_dp4a, l1_is_wina_q3=True) for _ in range(40)], iters=200)

        assert cos_u4 > 0.999 and cos_q3 > 0.999
        results[f"M={M}"] = {
            "u4_cos": cos_u4,
            "u4_simt_ms": t_u4_simt,
            "u4_dp4a_ms": t_u4_dp4a,
            "u4_speedup": t_u4_simt / t_u4_dp4a,
            "q3_cos": cos_q3,
            "q3_simt_ms": t_q3_simt,
            "q3_dp4a_ms": t_q3_dp4a,
            "q3_speedup": t_q3_simt / t_q3_dp4a,
        }
        print(
            f"  -> M={M}: UINT4 {t_u4_simt:.3f}ms -> {t_u4_dp4a:.3f}ms ({t_u4_simt/t_u4_dp4a:.2f}x, cos={cos_u4:.6f}) | "
            f"UINT3 {t_q3_simt:.3f}ms -> {t_q3_dp4a:.3f}ms ({t_q3_simt/t_q3_dp4a:.2f}x, cos={cos_q3:.6f})"
        )
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print("=" * 88)
    print(f"TensorMMU Bleeding-Edge Upgrade Suite | GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1024**3):.2f} GiB)")
    print("=" * 88)

    summary = {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "stochastic_spec": bench_1_stochastic_speculation(device),
        "grammar_bitmask": bench_2_gpu_grammar_bitmask(device),
        "l2_persistence": bench_3_hardware_l2_persistence(device),
        "vmm_rht32_int4_kv": bench_4_vmm_and_rht32_int4_kv(device),
        "dp4a_moe": bench_5_dp4a_moe_decode(device),
    }
    print("\n" + "=" * 88)
    print("ALL 5 BLEEDING-EDGE UPGRADE BENCHMARKS & ASSERTIONS PASSED!")
    print("=" * 88)
    if os.environ.get("TMMU_BENCH_JSON"):
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
