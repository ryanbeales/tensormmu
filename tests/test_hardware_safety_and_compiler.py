"""Unit tests for hardware pre-flight safety checks and `.tmmu` cartridge sanitization."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from tensormmu.compiler import (
    default_cartridge_dir_for_model,
    find_existing_cartridge,
    is_compiled_cartridge,
    sanitize_cartridge_manifest,
)
from tensormmu.hardware_safety import (
    HostHardwareSnapshot,
    _check_gpu_common,
    _is_valid_tmmu_manifest,
    _parse_device_index,
)


def _make_hw(
    *,
    cuda_available: bool = True,
    cc: tuple[int, int] = (8, 9),
    total_vram_gb: float = 24.0,
    free_vram_gb: float = 22.0,
    shm_total_gb: float | None = 8.0,
) -> HostHardwareSnapshot:
    return HostHardwareSnapshot(
        os_name="posix",
        cuda_available=cuda_available,
        device_index=0,
        gpu_name="Test GPU",
        compute_capability=cc,
        total_vram_gb=total_vram_gb,
        free_vram_gb=free_vram_gb,
        total_ram_gb=64.0,
        avail_ram_gb=48.0,
        shm_total_gb=shm_total_gb,
        free_disk_gb=200.0,
        disk_checked_path="/tmp",
    )


class TestHardwareSafety(unittest.TestCase):
    def test_parse_device_index(self) -> None:
        self.assertEqual(_parse_device_index("cuda:0"), 0)
        self.assertEqual(_parse_device_index("cuda:2"), 2)
        self.assertEqual(_parse_device_index("cuda"), 0)
        self.assertEqual(_parse_device_index("cuda:bad"), 0)

    def test_is_valid_tmmu_manifest(self) -> None:
        self.assertTrue(_is_valid_tmmu_manifest({"format_version": "nvm_moe_v1", "layers": {}}))
        self.assertTrue(_is_valid_tmmu_manifest({"format_version": "nvm_v1", "layers": {}}))
        self.assertFalse(_is_valid_tmmu_manifest({"format_version": "nvm_moe_v1", "layers": []}))
        self.assertFalse(_is_valid_tmmu_manifest({"format_version": "gguf_v3", "layers": {}}))
        self.assertFalse(_is_valid_tmmu_manifest(None))

    def test_check_gpu_common_validation(self) -> None:
        # Valid sm_89
        warnings: list[str] = []
        errors: list[str] = []
        _check_gpu_common(_make_hw(cc=(8, 9)), warnings, errors)
        self.assertEqual(errors, [])

        # Valid Blackwell sm_120
        warnings, errors = [], []
        _check_gpu_common(_make_hw(cc=(12, 0)), warnings, errors)
        self.assertEqual(errors, [])

        # Unsupported Turing sm_75
        warnings, errors = [], []
        _check_gpu_common(_make_hw(cc=(7, 5)), warnings, errors)
        self.assertTrue(any("sm_80+" in e for e in errors))

        # No CUDA GPU
        warnings, errors = [], []
        _check_gpu_common(_make_hw(cuda_available=False, cc=(0, 0)), warnings, errors)
        self.assertTrue(len(errors) >= 1)

        # Small /dev/shm triggers warning
        warnings, errors = [], []
        _check_gpu_common(_make_hw(cc=(8, 9), shm_total_gb=0.06), warnings, errors)
        self.assertEqual(errors, [])
        self.assertTrue(any("/dev/shm" in w for w in warnings))


class TestCartridgeHelpersAndSanitize(unittest.TestCase):
    def test_cartridge_path_and_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = default_cartridge_dir_for_model("Qwen/Qwen4-35B-A3B", checkpoints_dir=tmp)
            self.assertTrue(out.endswith("Qwen4-35B-A3B.tmmu"))
            self.assertFalse(is_compiled_cartridge(out))
            self.assertIsNone(find_existing_cartridge("Qwen/Qwen4-35B-A3B", checkpoints_dir=tmp))

            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"format_version": "nvm_moe_v1"}, f)

            self.assertTrue(is_compiled_cartridge(out))
            self.assertEqual(find_existing_cartridge("Qwen/Qwen4-35B-A3B", checkpoints_dir=tmp), out)

    def test_sanitize_cartridge_manifest_standalone_ple(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "format_version": "nvm_moe_v1",
                        "source_model": r"C:\Users\Ryan\.cache\huggingface\hub\models--Qwen--Qwen4-35B-A3B\snapshots\abc",
                        "ple_meta": {
                            "storage": "external",
                            "source_file": r"C:\Users\Ryan\models\model-00001.safetensors",
                            "source_key": "model.ple.weight",
                        },
                    },
                    f,
                )

            # Missing standalone ple_host.safetensors must fail loudly
            with self.assertRaises(RuntimeError):
                sanitize_cartridge_manifest(tmp, source_model="Qwen/Qwen4-35B-A3B")

            # Once standalone ple_host.safetensors exists, sanitize succeeds and removes local paths
            with open(os.path.join(tmp, "ple_host.safetensors"), "wb") as f:
                f.write(b"stub")

            cleaned = sanitize_cartridge_manifest(tmp, source_model="Qwen/Qwen4-35B-A3B")
            self.assertEqual(cleaned["source_model"], "Qwen/Qwen4-35B-A3B")
            self.assertEqual(cleaned["ple_meta"]["storage"], "standalone")
            self.assertEqual(cleaned["ple_meta"]["source_file"], "ple_host.safetensors")
            self.assertEqual(cleaned["ple_meta"]["source_key"], "weight")


if __name__ == "__main__":
    unittest.main()
