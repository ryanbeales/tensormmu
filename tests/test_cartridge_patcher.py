"""Unit tests for the `.tmmu` cartridge delta/LoRA patcher and v0.7.5 runtime fixes."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

from decompiler.cartridge_patcher import (
    dequantize_phase_c_weight,
    is_routed_expert_target,
    matches_target_modules,
    normalize_target_key,
    parse_layer_spec,
    parse_target_modules,
    patch_cartridge,
    requantize_phase_c_weight,
)
from runtime.lossless_bf16_kernels import compress_model_bf16_linears
from tensormmu.cli import build_parser
from tensormmu.compiler import sanitize_cartridge_manifest


def _build_synthetic_cartridge(root: Path) -> Tuple[Path, Dict[str, torch.Tensor]]:
    """Creates a minimal 2-layer (layers 18 & 19) `.tmmu` cartridge with int8, int4, and bf16 tensors."""
    cart = root / "Qwen4-Test.tmmu"
    layers_dir = cart / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    ref_weights: Dict[str, torch.Tensor] = {}

    w18_out = torch.randn(32, 64, dtype=torch.float32) * 0.05
    w18_down = torch.randn(32, 64, dtype=torch.float32) * 0.05
    b18_down = torch.randn(32, dtype=torch.bfloat16) * 0.01
    w18_qkv = (torch.randn(64, 32, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    q18_out = requantize_phase_c_weight(w18_out, quant_mode="int8", group_size=64, scale_dtype=torch.bfloat16)
    q18_down = requantize_phase_c_weight(
        w18_down, quant_mode="int4", group_size=64, scale_dtype=torch.bfloat16, bias=b18_down
    )
    ref_weights["18.linear_attn.out_proj"] = dequantize_phase_c_weight(
        q18_out["q_weight"], q18_out["scale"], "int8", 64, 32
    )
    ref_weights["18.mlp.shared_expert.down_proj"] = dequantize_phase_c_weight(
        q18_down["q_weight"], q18_down["scale"], "int4", 64, 32, group_size=64, wmin=q18_down["wmin"]
    )
    ref_weights["18.linear_attn.in_proj_qkv"] = w18_qkv.float()

    l18_core = {
        "layer.linear_attn.out_proj.q_weight": q18_out["q_weight"],
        "layer.linear_attn.out_proj.scale": q18_out["scale"],
        "layer.mlp.shared_expert.down_proj.q_weight": q18_down["q_weight"],
        "layer.mlp.shared_expert.down_proj.scale": q18_down["scale"],
        "layer.mlp.shared_expert.down_proj.wmin": q18_down["wmin"],
        "layer.mlp.shared_expert.down_proj.bias": q18_down["bias"],
        "layer.linear_attn.in_proj_qkv.weight": w18_qkv,
    }
    safetensors_save_file(l18_core, str(layers_dir / "layer_018_core.safetensors"))
    safetensors_save_file(
        {"pages": torch.zeros((4, 16), dtype=torch.uint8)}, str(layers_dir / "layer_018_pages.safetensors")
    )

    w19_o = torch.randn(32, 64, dtype=torch.float32) * 0.05
    w19_down = torch.randn(32, 64, dtype=torch.float32) * 0.05
    q19_o = requantize_phase_c_weight(w19_o, quant_mode="int8", group_size=64, scale_dtype=torch.bfloat16)
    q19_down = requantize_phase_c_weight(w19_down, quant_mode="int8", group_size=64, scale_dtype=torch.bfloat16)
    ref_weights["19.self_attn.o_proj"] = dequantize_phase_c_weight(
        q19_o["q_weight"], q19_o["scale"], "int8", 64, 32
    )
    ref_weights["19.mlp.shared_expert.down_proj"] = dequantize_phase_c_weight(
        q19_down["q_weight"], q19_down["scale"], "int8", 64, 32
    )

    l19_core = {
        "layer.self_attn.o_proj.q_weight": q19_o["q_weight"],
        "layer.self_attn.o_proj.scale": q19_o["scale"],
        "layer.mlp.shared_expert.down_proj.q_weight": q19_down["q_weight"],
        "layer.mlp.shared_expert.down_proj.scale": q19_down["scale"],
    }
    safetensors_save_file(l19_core, str(layers_dir / "layer_019_core.safetensors"))
    safetensors_save_file(
        {"pages": torch.zeros((4, 16), dtype=torch.uint8)}, str(layers_dir / "layer_019_pages.safetensors")
    )

    safetensors_save_file({"weight": torch.zeros((8, 8), dtype=torch.bfloat16)}, str(cart / "ple_host.safetensors"))
    safetensors_save_file({"vis": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(cart / "vision.safetensors"))

    manifest = {
        "format_version": "nvm_moe_v1",
        "source_model": "Qwen/Qwen4-35B-A3B",
        "num_total_layers": 20,
        "layers_qualname": "model.language_model.layers",
        "layers": {
            "18": {
                "core_file": "layers/layer_018_core.safetensors",
                "pages_file": "layers/layer_018_pages.safetensors",
                "quant_linears": {
                    "linear_attn.out_proj": {
                        "in_features": 64,
                        "out_features": 32,
                        "quant_mode": "int8",
                        "group_size": 64,
                        "has_bias": False,
                        "has_wmin": False,
                    },
                    "mlp.shared_expert.down_proj": {
                        "in_features": 64,
                        "out_features": 32,
                        "quant_mode": "int4",
                        "group_size": 64,
                        "has_bias": True,
                        "has_wmin": True,
                    },
                },
            },
            "19": {
                "core_file": "layers/layer_019_core.safetensors",
                "pages_file": "layers/layer_019_pages.safetensors",
                "quant_linears": {
                    "self_attn.o_proj": {
                        "in_features": 64,
                        "out_features": 32,
                        "quant_mode": "int8",
                        "group_size": 64,
                        "has_bias": False,
                        "has_wmin": False,
                    },
                    "mlp.shared_expert.down_proj": {
                        "in_features": 64,
                        "out_features": 32,
                        "quant_mode": "int8",
                        "group_size": 64,
                        "has_bias": False,
                        "has_wmin": False,
                    },
                },
            },
        },
    }
    with open(cart / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return cart, ref_weights


def _write_synthetic_gguf_lora(path: Path, tensors: Dict[str, torch.Tensor], alpha: Optional[float] = None) -> None:
    """Writes a minimal valid GGUF v3 LoRA adapter file (F32 tensors, ggml dim order `(ne0, ne1)`)."""
    def _wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, _wstr("qwen4exp")),
        ("general.type", 8, _wstr("adapter")),
        ("adapter.type", 8, _wstr("lora")),
    ]
    if alpha is not None:
        kvs.append(("adapter.lora.alpha", 6, struct.pack("<f", float(alpha))))

    alignment = 32
    header = bytearray()
    header += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, vt, payload in kvs:
        header += _wstr(k) + struct.pack("<I", vt) + payload

    data_chunks = []
    rel_off = 0
    for name, t in tensors.items():
        t_f32 = t.detach().to("cpu", dtype=torch.float32).contiguous()
        dims_ggml = tuple(reversed(t_f32.shape))
        header += _wstr(name) + struct.pack("<I", len(dims_ggml))
        for d in dims_ggml:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", 0, rel_off)
        raw = t_f32.numpy().tobytes()
        pad = (alignment - (len(raw) % alignment)) % alignment
        data_chunks.append(raw + b"\x00" * pad)
        rel_off += len(raw) + pad

    hdr_pad = (alignment - (len(header) % alignment)) % alignment
    with open(path, "wb") as f:
        f.write(bytes(header) + b"\x00" * hdr_pad)
        for ch in data_chunks:
            f.write(ch)


class TestCartridgePatcher(unittest.TestCase):
    def test_phase_c_roundtrip_int8_and_int4(self) -> None:
        for quant_mode in ("int8", "int4"):
            with self.subTest(quant_mode=quant_mode):
                torch.manual_seed(7)
                w = torch.randn(32, 128, dtype=torch.float32) * 0.08
                bias = torch.randn(32, dtype=torch.bfloat16) * 0.01

                q0 = requantize_phase_c_weight(
                    w, quant_mode=quant_mode, group_size=64, scale_dtype=torch.bfloat16, bias=bias
                )
                w_deq0 = dequantize_phase_c_weight(
                    q0["q_weight"], q0["scale"], quant_mode, 128, 32, group_size=64, wmin=q0.get("wmin")
                )

                # Zero-delta round-trip identity check
                q_zero = requantize_phase_c_weight(
                    w_deq0, quant_mode=quant_mode, group_size=64, scale_dtype=torch.bfloat16, bias=q0["bias"]
                )
                w_deq_zero = dequantize_phase_c_weight(
                    q_zero["q_weight"],
                    q_zero["scale"],
                    quant_mode,
                    128,
                    32,
                    group_size=64,
                    wmin=q_zero.get("wmin"),
                )
                max_err_zero = (w_deq_zero - w_deq0).abs().max().item()
                self.assertLess(max_err_zero, 2e-3 if quant_mode == "int8" else 1.5e-2)
                self.assertTrue(torch.equal(q_zero["bias"], q0["bias"]))

                # Non-zero LoRA delta check
                lora_a = torch.randn(8, 128, dtype=torch.float32) * 0.02
                lora_b = torch.randn(32, 8, dtype=torch.float32) * 0.02
                delta = (16.0 / 8.0) * (lora_b @ lora_a)
                target_w = w_deq0 + delta

                q_new = requantize_phase_c_weight(
                    target_w, quant_mode=quant_mode, group_size=64, scale_dtype=torch.bfloat16, bias=bias
                )
                w_deq_new = dequantize_phase_c_weight(
                    q_new["q_weight"], q_new["scale"], quant_mode, 128, 32, group_size=64, wmin=q_new.get("wmin")
                )
                cos = torch.nn.functional.cosine_similarity(w_deq_new.flatten(), target_w.flatten(), dim=0).item()
                self.assertGreater(cos, 0.9999 if quant_mode == "int8" else 0.995)

    def test_key_normalization_qwen4_peft_and_gguf(self) -> None:
        self.assertEqual(
            normalize_target_key("model.language_model.layers.18.linear_attn.out_proj.weight"),
            (18, "linear_attn.out_proj", None),
        )
        self.assertEqual(
            normalize_target_key("base_model.model.model.language_model.layers.19.self_attn.o_proj.lora_A.weight"),
            (19, "self_attn.o_proj", "A"),
        )
        self.assertEqual(
            normalize_target_key("base_model.model.model.layers.22.mlp.shared_expert.down_proj.lora_B.default.weight"),
            (22, "mlp.shared_expert.down_proj", "B"),
        )
        self.assertEqual(normalize_target_key("blk.18.ssm_out.weight.lora_a"), (18, "linear_attn.out_proj", "A"))
        self.assertEqual(normalize_target_key("blk.19.attn_output.weight.lora_b"), (19, "self_attn.o_proj", "B"))
        self.assertEqual(
            normalize_target_key("blk.20.ffn_down_shexp.weight.lora_a"),
            (20, "mlp.shared_expert.down_proj", "A"),
        )

        self.assertTrue(is_routed_expert_target("mlp.experts.gate_proj"))
        self.assertFalse(is_routed_expert_target("mlp.shared_expert.down_proj"))
        self.assertFalse(is_routed_expert_target("mlp.gate"))

        self.assertEqual(parse_layer_spec("18-20,25", num_layers=40), {18, 19, 20, 25})
        mods = parse_target_modules("linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj")
        self.assertTrue(matches_target_modules("linear_attn.out_proj", mods))
        self.assertTrue(matches_target_modules("mlp.shared_expert.down_proj", mods))
        self.assertFalse(matches_target_modules("self_attn.q_proj", mods))

    def test_peft_lora_patch_hardlinks_and_preserves_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            base_cart, ref_w = _build_synthetic_cartridge(tmp_path)
            lora_dir = tmp_path / "my_peft_lora"
            lora_dir.mkdir()

            torch.manual_seed(101)
            a18 = torch.randn(4, 64, dtype=torch.bfloat16) * 0.05
            b18 = torch.randn(32, 4, dtype=torch.bfloat16) * 0.05
            a18_qkv = torch.randn(4, 32, dtype=torch.bfloat16) * 0.05
            b18_qkv = torch.randn(64, 4, dtype=torch.bfloat16) * 0.05
            safetensors_save_file(
                {
                    "base_model.model.model.language_model.layers.18.linear_attn.out_proj.lora_A.weight": a18,
                    "base_model.model.model.language_model.layers.18.linear_attn.out_proj.lora_B.weight": b18,
                    "base_model.model.model.language_model.layers.18.linear_attn.in_proj_qkv.lora_A.weight": a18_qkv,
                    "base_model.model.model.language_model.layers.18.linear_attn.in_proj_qkv.lora_B.weight": b18_qkv,
                },
                str(lora_dir / "adapter_model.safetensors"),
            )
            with open(lora_dir / "adapter_config.json", "w", encoding="utf-8") as f:
                json.dump({"r": 4, "lora_alpha": 8}, f)

            base_l18_bytes = (base_cart / "layers" / "layer_018_core.safetensors").read_bytes()
            out_cart = tmp_path / "Qwen4-Patched.tmmu"

            res = patch_cartridge(
                base_cartridge_dir=str(base_cart),
                patch_spec=str(lora_dir),
                out_dir=str(out_cart),
                scale=1.0,
            )
            self.assertEqual(res.mode, "peft_lora")
            self.assertEqual(res.num_tensors_patched, 2)
            self.assertEqual(res.modified_layers, [18])
            self.assertFalse(res.reused_cached)

            # Base cartridge remains untouched
            self.assertEqual((base_cart / "layers" / "layer_018_core.safetensors").read_bytes(), base_l18_bytes)

            # Untouched files are hardlinked when FS permits (else cleanly symlinked/copied)
            self.assertIn(res.clone_strategy, ("hardlink", "symlink", "copy"))
            self.assertEqual(
                (base_cart / "ple_host.safetensors").read_bytes(),
                (out_cart / "ple_host.safetensors").read_bytes(),
            )
            self.assertEqual(
                (base_cart / "layers" / "layer_018_pages.safetensors").read_bytes(),
                (out_cart / "layers" / "layer_018_pages.safetensors").read_bytes(),
            )
            self.assertEqual(
                (base_cart / "layers" / "layer_019_core.safetensors").read_bytes(),
                (out_cart / "layers" / "layer_019_core.safetensors").read_bytes(),
            )
            if res.clone_strategy == "hardlink":
                self.assertEqual(
                    os.stat(base_cart / "ple_host.safetensors").st_ino,
                    os.stat(out_cart / "ple_host.safetensors").st_ino,
                )
                self.assertEqual(
                    os.stat(base_cart / "layers" / "layer_018_pages.safetensors").st_ino,
                    os.stat(out_cart / "layers" / "layer_018_pages.safetensors").st_ino,
                )
                self.assertEqual(
                    os.stat(base_cart / "layers" / "layer_019_core.safetensors").st_ino,
                    os.stat(out_cart / "layers" / "layer_019_core.safetensors").st_ino,
                )
            self.assertNotEqual(
                os.stat(base_cart / "layers" / "layer_018_core.safetensors").st_ino,
                os.stat(out_cart / "layers" / "layer_018_core.safetensors").st_ino,
            )

            with safe_open(str(out_cart / "layers" / "layer_018_core.safetensors"), framework="pt", device="cpu") as sf:
                w18_got = dequantize_phase_c_weight(
                    sf.get_tensor("layer.linear_attn.out_proj.q_weight"),
                    sf.get_tensor("layer.linear_attn.out_proj.scale"),
                    "int8",
                    64,
                    32,
                )
                qkv_got = sf.get_tensor("layer.linear_attn.in_proj_qkv.weight").float()
            expected_out = ref_w["18.linear_attn.out_proj"] + 2.0 * (b18.float() @ a18.float())
            expected_qkv = ref_w["18.linear_attn.in_proj_qkv"] + 2.0 * (b18_qkv.float() @ a18_qkv.float())
            self.assertGreater(
                torch.nn.functional.cosine_similarity(w18_got.flatten(), expected_out.flatten(), dim=0).item(),
                0.9999,
            )
            self.assertTrue(torch.allclose(qkv_got, expected_qkv.to(torch.bfloat16).float(), atol=1e-3))

            man = json.loads((out_cart / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(man["patches"]), 1)
            self.assertEqual(man["patches"][0]["modified_layers"], [18])

            res2 = patch_cartridge(base_cartridge_dir=str(base_cart), patch_spec=str(lora_dir), out_dir=str(out_cart))
            self.assertTrue(res2.reused_cached)

            san = sanitize_cartridge_manifest(str(out_cart), source_model="Qwen/Qwen4-35B-A3B")
            self.assertFalse(os.path.isabs(san["patches"][0]["source"]))

    def test_bf16_safetensors_override_and_routed_expert_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            base_cart, _ = _build_synthetic_cartridge(tmp_path)
            src_repo = tmp_path / "heretic_bf16"
            src_repo.mkdir()

            torch.manual_seed(202)
            new_18_out = (torch.randn(32, 64) * 0.09).to(torch.bfloat16)
            new_18_down = (torch.randn(32, 64) * 0.09).to(torch.bfloat16)
            new_19_o = (torch.randn(32, 64) * 0.09).to(torch.bfloat16)
            safetensors_save_file(
                {
                    "model.language_model.layers.18.linear_attn.out_proj.weight": new_18_out,
                    "model.language_model.layers.18.mlp.shared_expert.down_proj.weight": new_18_down,
                },
                str(src_repo / "model-00001-of-00002.safetensors"),
            )
            safetensors_save_file(
                {
                    "model.language_model.layers.19.self_attn.o_proj.weight": new_19_o,
                    "model.language_model.layers.19.mlp.experts.gate_proj.weight": torch.zeros(
                        (4, 4), dtype=torch.bfloat16
                    ),
                },
                str(src_repo / "model-00002-of-00002.safetensors"),
            )
            idx_data = {
                "weight_map": {
                    "model.language_model.layers.18.linear_attn.out_proj.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.18.mlp.shared_expert.down_proj.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.19.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
                    "model.language_model.layers.19.mlp.experts.gate_proj.weight": "model-00002-of-00002.safetensors",
                }
            }
            with open(src_repo / "model.safetensors.index.json", "w", encoding="utf-8") as f:
                json.dump(idx_data, f)

            out_cart = tmp_path / "Qwen4-Heretic.tmmu"
            res = patch_cartridge(
                base_cartridge_dir=str(base_cart),
                patch_spec=str(src_repo),
                out_dir=str(out_cart),
                layers="18-19",
                target_modules="linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj",
            )
            self.assertEqual(res.mode, "safetensors_override")
            self.assertEqual(res.num_tensors_patched, 3)
            self.assertEqual(res.modified_layers, [18, 19])

            with safe_open(str(out_cart / "layers" / "layer_019_core.safetensors"), framework="pt", device="cpu") as sf:
                w19_got = dequantize_phase_c_weight(
                    sf.get_tensor("layer.self_attn.o_proj.q_weight"),
                    sf.get_tensor("layer.self_attn.o_proj.scale"),
                    "int8",
                    64,
                    32,
                )
            self.assertGreater(
                torch.nn.functional.cosine_similarity(w19_got.flatten(), new_19_o.float().flatten(), dim=0).item(),
                0.9999,
            )

            with self.assertRaisesRegex(ValueError, "routed MoE expert"):
                patch_cartridge(
                    base_cartridge_dir=str(base_cart),
                    patch_spec=str(src_repo),
                    out_dir=str(tmp_path / "fail_experts.tmmu"),
                    layers="19",
                    target_modules="mlp.experts.gate_proj",
                )

    def test_gguf_lora_patch_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            base_cart, ref_w = _build_synthetic_cartridge(tmp_path)
            gguf_path = tmp_path / "heretic-LoRA.gguf"

            torch.manual_seed(303)
            a19 = torch.randn(4, 64, dtype=torch.float32) * 0.04
            b19 = torch.randn(32, 4, dtype=torch.float32) * 0.04
            _write_synthetic_gguf_lora(
                gguf_path,
                {
                    "blk.19.attn_output.weight.lora_a": a19,
                    "blk.19.attn_output.weight.lora_b": b19,
                },
                alpha=None,
            )

            out_cart = tmp_path / "Qwen4-GGUF-Patched.tmmu"
            res = patch_cartridge(
                base_cartridge_dir=str(base_cart),
                patch_spec=str(gguf_path),
                out_dir=str(out_cart),
            )
            self.assertEqual(res.mode, "gguf_lora")
            self.assertEqual(res.num_tensors_patched, 1)
            self.assertEqual(res.modified_layers, [19])

            with safe_open(str(out_cart / "layers" / "layer_019_core.safetensors"), framework="pt", device="cpu") as sf:
                w19_got = dequantize_phase_c_weight(
                    sf.get_tensor("layer.self_attn.o_proj.q_weight"),
                    sf.get_tensor("layer.self_attn.o_proj.scale"),
                    "int8",
                    64,
                    32,
                )
            expected = ref_w["19.self_attn.o_proj"] + (b19 @ a19)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(w19_got.flatten(), expected.flatten(), dim=0).item(),
                0.9999,
            )

    def test_lossless_bf16_skips_gemma4_patch_embedder_input_proj(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for LosslessBF16Linear compression test")

        class _DummyPatchEmbedder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_proj = nn.Linear(768, 1152, bias=False, device="cuda", dtype=torch.bfloat16)

        class _DummyVision(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_embedder = _DummyPatchEmbedder()
                self.fc1 = nn.Linear(1152, 1152, bias=False, device="cuda", dtype=torch.bfloat16)

        vis = _DummyVision()
        compress_model_bf16_linears(vis, mode="core", min_numel=262_144)
        self.assertIsInstance(vis.patch_embedder.input_proj, nn.Linear)
        self.assertEqual(vis.patch_embedder.input_proj.weight.dtype, torch.bfloat16)

    def test_cli_patch_and_serve_patch_args(self) -> None:
        parser = build_parser()
        ns_patch = parser.parse_args(
            [
                "patch",
                "Qwen4-35B-A3B.tmmu",
                "--patch",
                "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3",
                "--layers",
                "18-39",
                "--target-modules",
                "linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj",
                "--scale",
                "0.8",
            ]
        )
        self.assertEqual(ns_patch.subcommand, "patch")
        self.assertEqual(ns_patch.layers, "18-39")
        self.assertAlmostEqual(ns_patch.scale, 0.8)

        ns_srv = parser.parse_args(
            [
                "serve",
                "--model",
                "Qwen/Qwen4-35B-A3B",
                "--patch",
                "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3",
                "--patch-layers",
                "18-39",
                "--patch-scale",
                "1.0",
            ]
        )
        self.assertEqual(ns_srv.subcommand, "serve")
        self.assertEqual(ns_srv.patch, "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3")
        self.assertEqual(ns_srv.patch_layers, "18-39")


if __name__ == "__main__":
    unittest.main()
