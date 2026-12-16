# syntax=docker/dockerfile:1
# ==============================================================================
# TensorMMU Container Image (Linux x86_64 / ARM64 + NVIDIA Ampere/Ada/Hopper/Blackwell sm_80+)
# - Built on slim Python 3.11 + PyTorch CUDA 12.8 wheels (which bundle `nvidia-cuda-nvrtc-cu12`
#   for JIT-compiled MoE-TLB & Zero-Copy kernels across sm_80..sm_120 without duplicating the
#   ~6 GB `nvidia/cuda:devel` toolkit).
# - Starts HTTP server immediately:
#     * GET  /livez          -> 200 OK immediately
#     * GET  /readyz         -> 503 while downloading/compiling/loading, 200 OK when ready
#     * POST /v1/messages    -> 503 (Retry-After: 10) until ready, then serves Anthropic SSE/JSON
#     * POST /v1/chat/completions -> 503 until ready, then serves OpenAI SSE/JSON
# ==============================================================================
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_MODULE_LOADING=LAZY \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/models/hf_cache \
    TMMU_CHECKPOINTS_DIR=/models/cartridges \
    TMMU_HOST=0.0.0.0 \
    TMMU_PORT=8000 \
    TMMU_DEFAULT_MAX_TOKENS=32768 \
    TMMU_THINKING_BUDGET=6144

# Minimal runtime OS deps (`libgomp1` for libtorch_cpu, `ca-certificates` for HF Hub HTTPS)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CUDA 12.8 wheels first for optimal Docker layer caching (supports sm_80..sm_120: RTX 30/40/50),
# register PyTorch's bundled `nvidia/*/lib` directories (including `libnvrtc.so.12`) with `ldconfig`,
# verify NVRTC resolves cleanly, and strip build-only headers/tests in the same layer.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.7.0" \
    && find /usr/local/lib/python3.11/site-packages/nvidia -maxdepth 2 -type d -name lib > /etc/ld.so.conf.d/nvidia-pip.conf \
    && ldconfig \
    && python -c "import torch; from torch.cuda._utils import _get_gpu_rtc_library; _get_gpu_rtc_library()" \
    && rm -rf /usr/local/lib/python3.11/site-packages/torch/include \
              /usr/local/lib/python3.11/site-packages/torch/test \
    && find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -exec rm -rf {} +

WORKDIR /app

# Install third-party Python dependencies from requirements.txt alone so
# edits to README.md, pyproject.toml, or Python source never bust this layer.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    env -u PIP_NO_CACHE_DIR pip install "setuptools>=68.0" wheel -r requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -exec rm -rf {} + \
    && mkdir -p /models/hf_cache /models/cartridges

# Pre-install editable package metadata & CLI entrypoints (`tmmu`, `tensormmu`)
# against package directory stubs so subsequent Python-only edits need zero `RUN` steps.
COPY pyproject.toml LICENSE ./
RUN printf "# TensorMMU\n" > README.md \
    && mkdir -p tensormmu runtime decompiler data \
    && touch tensormmu/__init__.py runtime/__init__.py decompiler/__init__.py data/__init__.py \
    && pip install --no-build-isolation --no-deps -e .

# Copy docs and Python packages with `COPY --link` so BuildKit constructs
# independent OCI layers and rebases manifests without downloading/extracting
# the CUDA + PyTorch base layers on Python-only commits.
COPY --link README.md /app/README.md
COPY --link docs /app/docs
COPY --link data /app/data
COPY --link decompiler /app/decompiler
COPY --link runtime /app/runtime
COPY --link tensormmu /app/tensormmu

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1

ENTRYPOINT ["tmmu", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
