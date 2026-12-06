# syntax=docker/dockerfile:1
# ==============================================================================
# TensorMMU Container Image (Linux x86_64 / ARM64 + NVIDIA Ampere/Ada/Hopper/Blackwell sm_80+)
# - Includes CUDA 12.8 NVRTC runtime headers for JIT-compiled MoE-TLB & Zero-Copy kernels
#   (supports RTX 30-series sm_86, RTX 40-series sm_89, RTX 50-series sm_120, and A100/H100/B200)
# - Starts HTTP server immediately:
#     * GET  /livez          -> 200 OK immediately
#     * GET  /readyz         -> 503 while downloading/compiling/loading, 200 OK when ready
#     * POST /v1/messages    -> 503 (Retry-After: 10) until ready, then serves Anthropic SSE/JSON
#     * POST /v1/chat/completions -> 503 until ready, then serves OpenAI SSE/JSON
# ==============================================================================
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_MODULE_LOADING=LAZY \
    HF_HOME=/models/hf_cache \
    TMMU_CHECKPOINTS_DIR=/models/cartridges \
    TMMU_HOST=0.0.0.0 \
    TMMU_PORT=8000 \
    TMMU_DEFAULT_MAX_TOKENS=32768 \
    TMMU_THINKING_BUDGET=6144

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3.11-venv \
        python3-pip \
        curl \
        git \
        ca-certificates \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && python -m pip install --upgrade pip setuptools wheel \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CUDA 12.8 wheels first for optimal Docker layer caching (supports sm_80..sm_120: RTX 30/40/50)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch>=2.7.0

WORKDIR /app

# Install third-party Python dependencies from requirements.txt alone so
# edits to README.md, pyproject.toml, or Python source never bust this layer.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    env -u PIP_NO_CACHE_DIR pip install -r requirements.txt \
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
# the ~7 GB CUDA + PyTorch base layers on Python-only commits.
COPY --link README.md /app/README.md
COPY --link docs /app/docs
COPY --link data /app/data
COPY --link decompiler /app/decompiler
COPY --link runtime /app/runtime
COPY --link tensormmu /app/tensormmu

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/livez || exit 1

ENTRYPOINT ["tmmu", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
