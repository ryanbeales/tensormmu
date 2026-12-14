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

All deployment changes **must** be made via GitOps in **`https://github.com/ryanbeales/personal-k8s-config`** (ArgoCD reconciles the `llama` namespace from `main`):

- **RTX 4090 (24 GB, `crobputer`, `Qwen4-35B-A3B`):**
  - `ai-services/tensormmu-qwen3-next-80b/deployment.yaml`
- **RTX 5060 Ti (16 GB, `crobceratops`, `Gemma-4-26B-A4B-it`):**
  - `ai-services/tensormmu-qwen4-5060ti/deployment.yaml`

### Standard Rollout Procedure
1. Push the TensorMMU update, tag it, and publish the GitHub Release; wait for the `Build & Publish Docker Image (GHCR)` workflow (`ghcr.io/ryanbeales/tensormmu:latest` / `:vX.Y.Z`) to finish.
2. In `ryanbeales/personal-k8s-config`, edit the target `deployment.yaml`:
   - Update any env vars (`TMMU_MODEL`, `TMMU_TLB_SLOTS`, `TMMU_DRAFT_MODE`, etc.) as needed.
   - Bump the pod template annotation `tensormmu.dev/release: vX.Y.Z-<short-sha>` to trigger a clean rollout when pulling `:latest`.
3. Commit and push to `main` in `personal-k8s-config` (either from a local clone or via `gh api` / GitHub PR if preferred).
4. Let ArgoCD sync the deployment, then monitor readiness with read-only `kubectl -n llama get pods` and `kubectl -n llama logs`.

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
