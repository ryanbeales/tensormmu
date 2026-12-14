---
description: TensorMMU release workflow (Git tags + GitHub Releases) and strict GitOps policy for personal-k8s-config deployments.
---

# TensorMMU Agent Guidelines

These rules apply to every session working in this repository.

---

## 1. Versioning, Git Tagging & GitHub Releases

Whenever shipping code, kernel, runtime, CLI, or Dockerfile updates:

1. **Bump the version** consistently in both `pyproject.toml` and `tensormmu/__init__.py` (semver: `vMAJOR.MINOR.PATCH`).
2. **Commit and push** to `origin/main`.
3. **Create and push an annotated Git tag** for the release:
   ```powershell
   git tag -a vX.Y.Z -m "TensorMMU vX.Y.Z"
   git push origin vX.Y.Z
   ```
4. **Publish a GitHub Release** for every pushed tag so the Releases page always stays in sync with tags:
   ```powershell
   gh release create vX.Y.Z --title "TensorMMU vX.Y.Z" --latest --notes "## Highlights`n- ..."
   ```
5. **Docs-only updates** (`*.md`, `docs/**`, `deploy/**`) do not require a version bump or new tag unless explicitly requested (they are ignored by `.github/workflows/docker-publish.yml`).

---

## 2. Kubernetes Deployments: Strict GitOps (`personal-k8s-config`)

**NEVER directly mutate the live Kubernetes cluster** for TensorMMU deployments.
- Do **not** run `kubectl apply`, `kubectl patch`, `kubectl edit`, `kubectl set env`, `kubectl set image`, `kubectl scale`, or `kubectl rollout restart` directly against the cluster.
- **Read-only inspection is fine:** `kubectl get`, `kubectl describe`, `kubectl logs`, and `kubectl exec` for read-only health checks or benchmarks.

All deployment changes **must** be made via GitOps in **`https://github.com/ryanbeales/personal-k8s-config`** (local clone: `C:\Users\Ryan\src\personal-k8s-config`; ArgoCD reconciles the `llama` namespace from `main` via `ApplicationSet/personal-k8s-applications` with `selfHeal: true`):

- **RTX 4090 (24 GB, `sm_89`, `crobputer`, `Qwen4-35B-A3B`):**
  - `ai-services/tensormmu-qwen3-next-80b/deployment.yaml` (uses `local-path` PVC + `dedicated=crobputer:NoSchedule` toleration).
- **RTX 5060 Ti (16 GB, `sm_120`, PCIe Gen4 x8, `crobceratops`, `Gemma-4-26B-A4B-it`):**
  - `ai-services/tensormmu-qwen4-5060ti/deployment.yaml` (selects `nvidia.com/gpu.product: NVIDIA-GeForce-RTX-5060-Ti`, **must use `crobasaurusrex-nfs` StorageClass** due to limited local disk, and shares ~2.1 GiB VRAM with `kokoro`, `frigate`, and `go2rtc` — keep those services running and let TensorMMU adapt to the ~13.5 GiB free VRAM).
  - Mutually exclusive on `crobceratops` with `ai-services/llama-gemma4-26b-iq2/deployment.yaml` — never run both at `replicas: 1` simultaneously.
- **Note on `crobasaurusrex`:** Control-plane + NFS server (`crobasaurusrex-nfs`) with an RTX 3060 (12 GB, `sm_86`), not the 5060 Ti.

### Standard Rollout Procedure
1. Push the TensorMMU update, tag it, and publish the GitHub Release; wait for the `Build & Publish Docker Image (GHCR)` workflow (`ghcr.io/ryanbeales/tensormmu:latest` / `:vX.Y.Z`) to finish.
2. In `C:\Users\Ryan\src\personal-k8s-config`, create a feature branch and edit the target `deployment.yaml`:
   - Update any env vars (`TMMU_MODEL`, `TMMU_TLB_SLOTS`, `TMMU_DRAFT_MODE`, `TMMU_KV_CACHE_DTYPE`, etc.) as needed.
   - Bump the pod template annotation `tensormmu.dev/release: vX.Y.Z-<short-sha>` to trigger a clean rollout when pulling `:latest`.
3. Push the branch and open a Pull Request (`main` has branch protection requiring a PR and passing `Validate Manifests` status check; direct pushes to `main` are rejected).
4. Once `Validate Manifests` passes, squash-merge the PR (`gh pr merge --squash --delete-branch`), let ArgoCD sync the deployment, and monitor readiness with read-only `kubectl -n llama get pods` and `kubectl -n llama logs`.

---

## 3. Documentation Conventions

- Keep `README.md` concise and scannable (headline benchmarks, quickstart examples for Qwen4 and Gemma 4, agent client snippets, and doc links).
- Put model-specific tuning and hardware guides in `docs/QWEN4.md` and `docs/GEMMA4.md`, and deep-dive architecture/kernel/comparison details in `docs/ARCHITECTURE.md`.

---

## 4. Container Image Conventions (`Dockerfile` & `docker-compose.yml`)

- Keep `Dockerfile` on **`python:3.11-slim-bookworm`** (with `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`) rather than `nvidia/cuda:*-devel`, which duplicates the ~6 GB CUDA toolkit already bundled in PyTorch's `cu128` wheels.
- Keep PyTorch's bundled `nvidia/*/lib` directories registered via `/etc/ld.so.conf.d/nvidia-pip.conf` + `ldconfig`, and retain the build-time `_get_gpu_rtc_library()` check so NVRTC (`libnvrtc.so.12`) resolves cleanly without `/usr/local/cuda`.
- TensorMMU NVRTC kernels must remain self-contained (zero `#include` directives against CUDA toolkit headers and zero `nvcc` / `torch.utils.cpp_extension` dependencies).
- Keep `curl`-free healthchecks (Python `urllib.request`) in both `Dockerfile` and `docker-compose.yml`, and preserve `COPY --link` layers so Python-only commits rebuild without touching the PyTorch base layer.

---

## 5. Pre-Compiled `.tmmu` Cartridge Releases (Hugging Face Hub)

- `.tmmu` cartridges are standalone directories of `.safetensors`, `.json`, and `.bin` (N-gram PLE) files — never GGUF.
- Before uploading an existing local cartridge to Hugging Face Hub, run `tmmu sanitize <cartridge_dir> --source-model <org/repo>` so `manifest.json` contains no local filesystem paths (`source_model` or external `ple_meta.source_file`) and uses standalone `ple_host.safetensors`.
- Preserve automatic detection of pre-compiled Hugging Face `.tmmu` repos (`manifest.json` with `format_version: "nvm_*"`) across `tmmu check`, `tmmu compile`, and `tmmu serve` so users can pull and serve published cartridges without recompiling.

---

## 6. Runtime, CUDA Graph & Multimodal Vision Guardrails

- **Transformers 5.26+ & CUDA Graph Safety:**
  - Read RMSNorm epsilon defensively (`getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))`) since `Gemma4RMSNorm` uses `variance_epsilon`.
  - Never call `@dynamic_rope_update`-wrapped `rotary_emb.forward()` inside `torch.cuda.graph(...)` (it triggers a `.item()` GPU→CPU sync); compute RoPE directly from `*_inv_freq` on GPU.
  - Only capture DFlash draft/commit CUDA graphs when `dflash_is_causal` is True; bidirectional DFlash v1 drafters (e.g., `z-lab/gemma-4-26B-A4B-it-DFlash`) must run eager.
  - Forward `l1_is_rht64` to every direct MoE kernel launch path (`CUDAGraphDecodeRunner`, `NativeMTP`, etc.) whenever `RHT64` is enabled on `W3A8` pages.
- **Zero-Recompile Multimodal Vision (`VisionSidecar`):**
  - Keep visual preprocessing pure-PIL (`Qwen2VLImageProcessorPil` + `AutoTokenizer`, zero `torchvision` or `xgrammar` dependencies) and resolve local HF snapshot paths (`models--org--repo/snapshots/...`) to `org/repo` when auto-extracting `vision.safetensors`.
  - Preserve `TMMU_VISION_DEVICE=auto` (GPU-resident on 24 GB+ GPUs; `cpu_on_demand` with automatic CPU-forward fallback when free VRAM is below `param_bytes + 384 MiB` on 16 GB GPUs).
  - Keep `RadixPrefixCache` multimodal keys isolated per image via SHA-256 negative pseudo-IDs and propagate M-RoPE `rope_delta` into `CUDAGraphDecodeRunner`.
