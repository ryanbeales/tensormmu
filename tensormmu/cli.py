r"""TensorMMU (`tmmu`) Unified CLI: Hardware Check, Streaming Model Compilation & Agent Server.

Examples:
  # 1. Pre-flight check whether a Hugging Face model or local cartridge fits your GPU:
  tmmu check Qwen/Qwen3-Next-80B-A3B-Instruct
  tmmu check checkpoints/gemma-4-26B-A4B-it-nvm-moe.nvm

  # 2. Download & stream-compile a Hugging Face checkpoint (< 5 GB peak compile VRAM):
  tmmu compile google/gemma-4-26B-A4B-it -o checkpoints/gemma-4-26B-A4B-it.tmmu

  # 3. Start OpenAI + Anthropic (`/v1/messages`) + K8s (`/livez`, `/readyz`) server:
  #    If `--model` is a Hugging Face repo ID not yet compiled, the HTTP server starts immediately,
  #    responds `503 Service Unavailable` on `/readyz` & `/v1/messages` while downloading/compiling,
  #    and flips to `200 OK` automatically once loaded!
  tmmu serve --model checkpoints/gemma-4-26B-A4B-it-nvm-moe.nvm --port 8000
  tmmu serve --model Qwen/Qwen3-Next-80B-A3B-Instruct --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import List, Optional

if os.name != "nt":
    if os.path.exists("/dev/dxg"):
        # Avoid CUDA VMM `cuMemAddressReserve` (`dxgkio_reserve_gpu_va: Ioctl failed: -75`) under WSL2 `dxgkrnl`.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from aiohttp import web

from runtime.openai_server import (
    DEFAULT_AGENT_MAX_TOKENS,
    DEFAULT_THINKING_BUDGET,
    TensorMMUEngine,
    create_tensormmu_web_app,
)
from tensormmu import __version__
from tensormmu.compiler import (
    download_and_compile_model,
    find_existing_cartridge,
    is_compiled_cartridge,
    sanitize_cartridge_manifest,
)
from tensormmu.hardware_safety import assess_cartridge_fit, assess_compile_fit


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int_opt(name: str) -> Optional[int]:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return None
    return int(val.strip())


def pick_default_cartridge(checkpoints_dir: str) -> Optional[str]:
    preferred = [
        "gemma-4-26B-A4B-it.tmmu",
        "gemma-4-26B-A4B-it-nvm-moe.nvm",
        "Qwen3-Next-80B-A3B-Instruct.tmmu",
        "Qwen3-Next-80B-A3B-Instruct-nvm-moe.nvm",
        "gemma-4-E4B-it-attn-int8.nvm",
        "gemma-4-31B-it-nvm-hybrid.nvm",
    ]
    for name in preferred:
        cand = os.path.join(checkpoints_dir, name)
        if is_compiled_cartridge(cand):
            return os.path.abspath(cand)
    if os.path.isdir(checkpoints_dir):
        for entry in sorted(os.listdir(checkpoints_dir)):
            cand = os.path.join(checkpoints_dir, entry)
            if (entry.endswith(".tmmu") or entry.endswith(".nvm")) and is_compiled_cartridge(cand):
                return os.path.abspath(cand)
    return None


def _cmd_check(args: argparse.Namespace) -> int:
    os.environ["TMMU_GDN_IN_PROJ_DTYPE"] = str(args.gdn_in_proj_dtype).strip().lower()
    os.environ["TMMU_KV_CACHE_DTYPE"] = str(args.kv_cache_dtype).strip().lower()
    if getattr(args, "lossless_bf16", None) is not None:
        os.environ["TMMU_LOSSLESS_BF16"] = str(args.lossless_bf16).strip().lower()
    if getattr(args, "l1_mixed_q4_layers", None) is not None:
        os.environ["TMMU_L1_MIXED_Q4_LAYERS"] = str(args.l1_mixed_q4_layers).strip()
    if getattr(args, "l1_mixed_q2_layers", None) is not None:
        os.environ["TMMU_L1_MIXED_Q2_LAYERS"] = str(args.l1_mixed_q2_layers).strip()
    if getattr(args, "protect_rare_experts", None) is not None:
        os.environ["TMMU_PROTECT_RARE_EXPERTS"] = "1" if args.protect_rare_experts else "0"
    target = args.target
    existing = find_existing_cartridge(target, checkpoints_dir=args.checkpoints_dir)
    if existing is not None:
        fit = assess_cartridge_fit(
            cartridge_dir=existing,
            device=args.device,
            requested_vm_mode=args.vm_mode,
            requested_tlb_slots=args.tlb_slots,
        )
    else:
        fit = assess_compile_fit(
            model_id_or_path=target,
            out_dir=args.checkpoints_dir,
            device=args.device,
            requested_vm_mode=args.vm_mode,
            requested_tlb_slots=args.tlb_slots,
        )

    if args.json:
        print(json.dumps(fit.to_dict(), indent=2), flush=True)
    else:
        print(fit.format_banner(), flush=True)
    return 0 if fit.ok_to_proceed else 2


def _cmd_compile(args: argparse.Namespace) -> int:
    try:
        cart_dir = download_and_compile_model(
            model_id_or_path=args.model,
            out_dir=args.output,
            checkpoints_dir=args.checkpoints_dir,
            device=args.device,
            tlb_slots=args.tlb_slots,
            attn_quant=args.attn_quant,
            shared_mlp_quant=args.shared_mlp_quant,
            lm_head_quant=args.lm_head_quant,
            expert_group_size=args.expert_group_size,
            calibrate_drafter=args.calibrate_drafter,
            calibrate_lookahead=args.calibrate_lookahead,
            force=args.force,
            recompile=args.recompile,
        )
        print(f"\n[TensorMMU] Ready to serve: tmmu serve --model \"{cart_dir}\"", flush=True)
        return 0
    except Exception as exc:
        print(f"[TensorMMU ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


def _cmd_sanitize(args: argparse.Namespace) -> int:
    try:
        manifest = sanitize_cartridge_manifest(
            cartridge_dir=args.cartridge_dir,
            source_model=args.source_model,
        )
        print(
            f"[TensorMMU] Sanitized `{os.path.abspath(args.cartridge_dir)}/manifest.json` "
            f"(source_model={manifest.get('source_model')!r}).",
            flush=True,
        )
        return 0
    except Exception as exc:
        print(f"[TensorMMU ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


def _cmd_patch(args: argparse.Namespace) -> int:
    from decompiler.cartridge_patcher import patch_cartridge

    existing = find_existing_cartridge(args.base_cartridge, checkpoints_dir=args.checkpoints_dir)
    base_dir = existing or args.base_cartridge
    try:
        res = patch_cartridge(
            base_cartridge_dir=base_dir,
            patch_spec=args.patch,
            out_dir=args.out,
            subfolder=args.subfolder,
            revision=args.revision,
            scale=args.scale,
            layers=args.layers,
            target_modules=args.target_modules,
            in_place=args.in_place,
            allow_missing=args.allow_missing,
            force=args.force,
            device=args.device,
        )
        print(
            f"\n[TensorMMU] Patched cartridge ready ({res.num_tensors_patched} tensors, "
            f"mode={res.mode}, clone={res.clone_strategy}):\n"
            f"  tmmu serve --model \"{res.out_dir}\"",
            flush=True,
        )
        return 0
    except Exception as exc:
        print(f"[TensorMMU ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


def _cmd_calibrate_sensitivity(args: argparse.Namespace) -> int:
    from runtime.layer_sensitivity import calibrate_layer_sensitivity

    existing = find_existing_cartridge(args.cartridge_dir, checkpoints_dir=args.checkpoints_dir)
    target_dir = existing or args.cartridge_dir
    try:
        calibrate_layer_sensitivity(
            cart_dir=target_dir,
            device=args.device,
            num_samples=args.samples,
            seq_len=args.seq_len,
            tlb_slots=args.tlb_slots,
            q4_layers_recommended=args.q4_layers,
            prompts_file=args.prompts_file,
            page_storage=args.page_storage,
            include_q2=args.include_q2,
        )
        return 0
    except Exception as exc:
        print(f"[TensorMMU ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


def _cmd_serve(args: argparse.Namespace) -> int:
    os.environ["TMMU_L2_WINA_RATIO"] = str(max(0.20, min(1.0, float(args.l2_wina_ratio))))
    os.environ["TMMU_L2_WINA_BITS"] = str(3 if int(args.l2_wina_bits) == 3 else 4)
    os.environ["TMMU_COLD_DROP_WEIGHT"] = str(max(0.0, min(0.20, float(args.cold_drop_weight))))
    os.environ["TMMU_GDN_IN_PROJ_DTYPE"] = str(args.gdn_in_proj_dtype).strip().lower()
    os.environ["TMMU_KV_CACHE_DTYPE"] = str(args.kv_cache_dtype).strip().lower()
    if getattr(args, "lossless_bf16", None) is not None:
        os.environ["TMMU_LOSSLESS_BF16"] = str(args.lossless_bf16).strip().lower()
    if getattr(args, "l1_mixed_q4_layers", None) is not None:
        os.environ["TMMU_L1_MIXED_Q4_LAYERS"] = str(args.l1_mixed_q4_layers).strip()
    if getattr(args, "l1_mixed_q2_layers", None) is not None:
        os.environ["TMMU_L1_MIXED_Q2_LAYERS"] = str(args.l1_mixed_q2_layers).strip()
    if getattr(args, "protect_rare_experts", None) is not None:
        os.environ["TMMU_PROTECT_RARE_EXPERTS"] = "1" if args.protect_rare_experts else "0"
    if args.dflash_model:
        os.environ["TMMU_DFLASH_MODEL"] = str(args.dflash_model).strip()
    if args.dflash_block_size is not None:
        os.environ["TMMU_DFLASH_BLOCK_SIZE"] = str(int(args.dflash_block_size))
    if args.dflash_adaptive is not None:
        os.environ["TMMU_DFLASH_ADAPTIVE"] = "1" if args.dflash_adaptive else "0"
    model_spec = args.model or args.nvm_dir or os.environ.get("TMMU_MODEL", "").strip()
    if not model_spec:
        picked = pick_default_cartridge(args.checkpoints_dir)
        if picked is None:
            print(
                "[TensorMMU ERROR] No `--model` / `TMMU_MODEL` specified and no compiled cartridges found in "
                f"`{os.path.abspath(args.checkpoints_dir)}`.\n"
                "Example: tmmu serve --model google/gemma-4-26B-A4B-it",
                file=sys.stderr,
                flush=True,
            )
            return 1
        model_spec = picked

    existing_cart = find_existing_cartridge(model_spec, checkpoints_dir=args.checkpoints_dir)
    if existing_cart is None and args.no_compile_if_missing:
        print(
            f"[TensorMMU ERROR] Cartridge `{model_spec}` not found and `--no-compile-if-missing` is set.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    hint_name = os.path.basename(existing_cart) if existing_cart else model_spec.rstrip("/\\").split("/")[-1]
    engine = TensorMMUEngine(
        nvm_dir=existing_cart,
        checkpoints_dir=args.checkpoints_dir,
        device=args.device,
        vm_mode=args.vm_mode,
        tlb_slots=args.tlb_slots,
        tlb_strategy=args.tlb_strategy,
        page_storage=args.page_storage,
        draft_mode=args.draft_mode,
        dflash_model=args.dflash_model,
        confidence_gated_moe=not args.no_confidence_gated_moe,
        auto_swap_model=args.auto_swap_model,
        default_max_tokens=args.max_tokens,
        default_thinking_budget=args.thinking_budget,
        force_unsafe_load=args.force,
        defer_load=True,
        target_model_hint=hint_name,
    )

    app = create_tensormmu_web_app(
        engine=engine,
        api_key=args.api_key,
        fail_livez_on_error=args.fail_livez_on_error,
    )

    def _bootstrap_worker() -> None:
        try:
            cart_to_load = existing_cart
            if cart_to_load is None:
                cart_to_load = download_and_compile_model(
                    model_id_or_path=model_spec,
                    checkpoints_dir=args.checkpoints_dir,
                    device=args.device,
                    tlb_slots=args.tlb_slots,
                    calibrate_drafter=args.calibrate_drafter,
                    calibrate_lookahead=args.calibrate_lookahead,
                    force=args.force,
                    on_progress=lambda st, msg, pct: engine.set_bootstrap_state(st, detail=msg, progress_pct=pct),
                )
            if getattr(args, "patch", None) and cart_to_load is not None:
                from decompiler.cartridge_patcher import patch_cartridge

                engine.set_bootstrap_state(
                    "patching",
                    detail=f"Applying cartridge patch `{args.patch}`...",
                    progress_pct=10.0,
                )
                patch_res = patch_cartridge(
                    base_cartridge_dir=cart_to_load,
                    patch_spec=str(args.patch).strip(),
                    out_dir=getattr(args, "patch_out", None) or None,
                    subfolder=getattr(args, "patch_subfolder", None) or None,
                    revision=getattr(args, "patch_revision", None) or None,
                    scale=float(getattr(args, "patch_scale", 1.0)),
                    layers=getattr(args, "patch_layers", None) or None,
                    target_modules=getattr(args, "patch_modules", None) or None,
                    in_place=False,
                    allow_missing=bool(getattr(args, "patch_allow_missing", False)),
                    progress_cb=lambda st, msg, pct: engine.set_bootstrap_state(st, detail=msg, progress_pct=pct),
                )
                cart_to_load = patch_res.out_dir
            if args.auto_calibrate_sensitivity and cart_to_load is not None:
                from runtime.layer_sensitivity import (
                    SENSITIVITY_PROFILE_FILENAME,
                    calibrate_layer_sensitivity,
                )

                sens_path = os.path.join(cart_to_load, SENSITIVITY_PROFILE_FILENAME)
                if not os.path.isfile(sens_path):
                    engine.set_bootstrap_state(
                        "calibrating",
                        detail="Measuring per-layer UINT4/UINT3/UINT2 sensitivity profile...",
                        progress_pct=15.0,
                    )
                    calibrate_layer_sensitivity(
                        cart_dir=cart_to_load,
                        device=args.device,
                        num_samples=int(os.environ.get("TMMU_CALIBRATE_SAMPLES", "6")),
                        seq_len=int(os.environ.get("TMMU_CALIBRATE_SEQ_LEN", "96")),
                        page_storage=args.page_storage or "nvme_mmap",
                        include_q2=True,
                    )
            engine.load_cartridge(
                nvm_dir=cart_to_load,
                vm_mode=args.vm_mode,
                tlb_slots=args.tlb_slots,
                tlb_strategy=args.tlb_strategy,
                page_storage=args.page_storage,
                draft_mode=args.draft_mode,
                dflash_model=args.dflash_model,
            )
            st = engine.status_dict()
            df_tag = f" ({st.get('dflash_model')})" if st.get("has_dflash2") else ""
            print(
                f"\n[TensorMMU READY] Serving `{st['active_model']}` on http://{args.host}:{args.port}\n"
                f"  OpenAI Endpoint    : http://{args.host}:{args.port}/v1/chat/completions\n"
                f"  Anthropic Endpoint : http://{args.host}:{args.port}/v1/messages\n"
                f"  K8s Probes         : /livez (200) | /readyz (200) | Playground: / | Architecture: /about\n"
                f"  Agent Defaults     : max_tokens={engine.default_max_tokens} | thinking_budget={engine.default_thinking_budget}\n"
                f"  Precision & Draft  : gdn_in_proj={st.get('gdn_in_proj_dtype')} | draft_mode={st.get('draft_mode')}{df_tag}\n"
                f"  CUDA Graph Mode    : {st.get('cuda_graph_mode')} | Allocated VRAM: {st.get('cuda_allocated_mb')} MiB\n",
                flush=True,
            )
        except Exception as exc:
            import traceback

            err_str = str(exc)
            engine.set_bootstrap_state("failed", detail=err_str, error=err_str)
            traceback.print_exc(file=sys.stderr)
            print(f"\n[TensorMMU BOOTSTRAP FAILED] {err_str}", file=sys.stderr, flush=True)
            if args.fail_fast:
                os._exit(1)

    async def _on_startup(_app: web.Application) -> None:
        loop = asyncio.get_running_loop()
        _app["bootstrap_task"] = loop.run_in_executor(None, _bootstrap_worker)

    app.on_startup.append(_on_startup)

    print("=" * 78, flush=True)
    print(f"  TensorMMU v{__version__} — HTTP/SSE Server Starting on http://{args.host}:{args.port}", flush=True)
    print(f"  Target Model : {existing_cart or model_spec}", flush=True)
    if getattr(args, "patch", None):
        print(f"  Patch Source : {args.patch} (scale={args.patch_scale})", flush=True)
    print("  Readiness    : /livez=200 immediately; /readyz & /v1/messages return 503 until model is loaded", flush=True)
    print("=" * 78, flush=True)

    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tmmu",
        description="TensorMMU: Hardware-Inspired GPU Virtual Memory & TLB Inference Server for Coding Agents.",
    )
    parser.add_argument("--version", action="version", version=f"tensormmu {__version__}")
    sub = parser.add_subparsers(dest="subcommand")

    # 1. `tmmu check`
    p_chk = sub.add_parser("check", help="Pre-flight check whether a HF model or compiled cartridge fits this GPU.")
    p_chk.add_argument("target", type=str, help="Hugging Face model ID (e.g. Qwen/Qwen3-Next-80B-A3B-Instruct) or cartridge path.")
    p_chk.add_argument("--checkpoints-dir", type=str, default=os.environ.get("TMMU_CHECKPOINTS_DIR", "checkpoints"))
    p_chk.add_argument("--device", type=str, default=os.environ.get("TMMU_DEVICE", "cuda:0"))
    p_chk.add_argument("--vm-mode", type=str, default="vm_paged", choices=["vm_paged", "all_resident"])
    p_chk.add_argument("--tlb-slots", type=int, default=None)
    p_chk.add_argument(
        "--gdn-in-proj-dtype",
        type=str,
        default=os.environ.get("TMMU_GDN_IN_PROJ_DTYPE", "auto"),
        choices=["auto", "fp8", "bf16", "int8", "int4"],
        help="Runtime GatedDeltaNet in_proj dtype for VRAM fit calculation (default: auto -> fp8 on sm_89+, bf16 otherwise).",
    )
    p_chk.add_argument(
        "--kv-cache-dtype",
        type=str,
        default=os.environ.get("TMMU_KV_CACHE_DTYPE", "int8"),
        choices=["int8", "int4", "bf16"],
        help="Active GPU KV cache dtype: int8 (default), int4 (WHT32 ~3.6x compression), or bf16.",
    )
    p_chk.add_argument(
        "--l1-mixed-q4-layers",
        type=str,
        default=os.environ.get("TMMU_L1_MIXED_Q4_LAYERS") or None,
        help="Per-layer sensitivity-aware UINT4/UINT3 split: 'auto', 'top:<N>', '<N>', or ranges like '0-3,36-39'.",
    )
    p_chk.add_argument(
        "--l1-mixed-q2-layers",
        type=str,
        default=os.environ.get("TMMU_L1_MIXED_Q2_LAYERS") or None,
        help="Per-layer UINT2+RHT64 downgrade for insensitive layers: 'auto', 'bottom:<N>', 'cos:<thresh>', or ranges like '10-25'.",
    )
    p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON fit report.")

    # 2. `tmmu compile`
    p_cmp = sub.add_parser(
        "compile",
        help="Download a pre-compiled `.tmmu` repo or stream-compile a Hugging Face model into a `.tmmu` cartridge.",
    )
    p_cmp.add_argument("model", type=str, help="Hugging Face repo ID (raw model or pre-compiled `.tmmu`) or local snapshot directory.")
    p_cmp.add_argument("-o", "--output", type=str, default=None, help="Output `.tmmu` cartridge directory.")
    p_cmp.add_argument("--checkpoints-dir", type=str, default=os.environ.get("TMMU_CHECKPOINTS_DIR", "checkpoints"))
    p_cmp.add_argument("--device", type=str, default=os.environ.get("TMMU_DEVICE", "cuda:0"))
    p_cmp.add_argument("--tlb-slots", type=int, default=_env_int_opt("TMMU_TLB_SLOTS"))
    p_cmp.add_argument("--attn-quant", type=str, default="int8", choices=["none", "int8", "int4", "hybrid_int8_int4"])
    p_cmp.add_argument("--shared-mlp-quant", type=str, default="int8", choices=["none", "int8", "int4"])
    p_cmp.add_argument("--lm-head-quant", type=str, default="auto", choices=["auto", "none", "int8"])
    p_cmp.add_argument("--expert-group-size", type=int, default=64)
    p_cmp.add_argument("--calibrate-drafter", action="store_true", help="Calibrate EagleLiteDraftHead after compiling.")
    p_cmp.add_argument("--calibrate-lookahead", action="store_true", help="Calibrate Cross-Layer Lookahead Router Bank.")
    p_cmp.add_argument("--recompile", action="store_true", help="Recompile even if target cartridge already exists.")
    p_cmp.add_argument("--force", action="store_true", default=_env_bool("TMMU_FORCE"), help="Proceed even if GPU/disk safety check warns/blocks.")

    # 3. `tmmu serve`
    p_srv = sub.add_parser("serve", help="Start OpenAI + Anthropic + Kubernetes-ready TensorMMU inference server.")
    p_srv.add_argument(
        "--model",
        type=str,
        default=None,
        help="Compiled `.tmmu`/`.nvm` path OR Hugging Face repo ID (pre-compiled `.tmmu` repo or raw model to auto-compile).",
    )
    p_srv.add_argument("--nvm-dir", type=str, default=None, help="Alias for `--model` (backwards compatibility).")
    p_srv.add_argument("--checkpoints-dir", type=str, default=os.environ.get("TMMU_CHECKPOINTS_DIR", "checkpoints"))
    p_srv.add_argument("--host", type=str, default=os.environ.get("TMMU_HOST", "127.0.0.1"))
    p_srv.add_argument("--port", type=int, default=int(os.environ.get("TMMU_PORT", "8000")))
    p_srv.add_argument("--device", type=str, default=os.environ.get("TMMU_DEVICE", "cuda:0"))
    p_srv.add_argument(
        "--vm-mode",
        type=str,
        default=os.environ.get("TMMU_VM_MODE", "vm_paged"),
        choices=["vm_paged", "all_resident"],
    )
    p_srv.add_argument("--tlb-slots", type=int, default=_env_int_opt("TMMU_TLB_SLOTS"))
    p_srv.add_argument(
        "--l2-wina-ratio",
        type=float,
        default=float(os.environ.get("TMMU_L2_WINA_RATIO", "0.50")),
        help="Active neuron keep ratio for L2 Zero-Copy `UINT4-WINA`/`UINT3-WINA` (default: 0.50; set 1.0 to disable).",
    )
    p_srv.add_argument(
        "--l2-wina-bits",
        type=int,
        choices=[3, 4],
        default=int(os.environ.get("TMMU_L2_WINA_BITS", "4")),
        help="Bit-width for L2 Zero-Copy WINA pages: 4 (`UINT4-WINA`) or 3 (`UINT3-WINA`, -30%% RAM & +43%% L2 capacity).",
    )
    p_srv.add_argument(
        "--cold-drop-weight",
        type=float,
        default=float(os.environ.get("TMMU_COLD_DROP_WEIGHT", "0.06")),
        help="Drop unmapped L3 NVMe cold experts below this normalized router weight (default: 0.06; 0.0 = exact, 0.09 = max speed).",
    )
    p_srv.add_argument("--tlb-strategy", type=str, default=os.environ.get("TMMU_TLB_STRATEGY") or None)
    p_srv.add_argument(
        "--page-storage",
        type=str,
        default=os.environ.get("TMMU_PAGE_STORAGE") or None,
        choices=["nvme_mmap", "pinned_ram", "pageable_ram"],
    )
    p_srv.add_argument(
        "--draft-mode",
        type=str,
        default=os.environ.get("TMMU_DRAFT_MODE", "two_tier"),
        choices=["two_tier", "dflash", "dflash_only", "mtp_only", "pld_only", "eagle_only", "none"],
        help="Speculative decoding strategy (use `dflash` for 8-token DFlash2 block-diffusion drafting).",
    )
    p_srv.add_argument(
        "--dflash-model",
        type=str,
        default=os.environ.get("TMMU_DFLASH_MODEL") or None,
        help="Optional DFlash2 block-diffusion drafter HF repo ID or local path (e.g. incoai/Qwen4-35B-A3B-DFlash2).",
    )
    p_srv.add_argument(
        "--dflash-block-size",
        type=int,
        default=_env_int_opt("TMMU_DFLASH_BLOCK_SIZE"),
        help="Optional DFlash2 parallel block-diffusion width (`2..16`, i.e. `1..15` draft tokens; defaults to checkpoint block_size).",
    )
    p_srv.add_argument(
        "--dflash-adaptive",
        dest="dflash_adaptive",
        action="store_true",
        default=None,
        help="Enable asymmetric saturation-EMA adaptive DFlash2 block sizing (`B in {6, 8, 10, 12}`, enabled by default).",
    )
    p_srv.add_argument(
        "--no-dflash-adaptive",
        dest="dflash_adaptive",
        action="store_false",
        help="Disable adaptive DFlash2 block sizing and pin a fixed block size.",
    )
    p_srv.add_argument(
        "--gdn-in-proj-dtype",
        type=str,
        default=os.environ.get("TMMU_GDN_IN_PROJ_DTYPE", "auto"),
        choices=["auto", "fp8", "bf16", "int8", "int4"],
        help="GatedDeltaNet in_proj precision: auto (fp8 on sm_89+, bf16 otherwise), fp8, bf16, int8, or int4 (-1.5..-2.1 GiB VRAM, zero recompile).",
    )
    p_srv.add_argument(
        "--kv-cache-dtype",
        type=str,
        default=os.environ.get("TMMU_KV_CACHE_DTYPE", "int8"),
        choices=["int8", "int4", "bf16"],
        help="Active GPU & CPU-prefix KV cache dtype: int8 (default), int4 (WHT32 outlier-free ~3.6x compression), or bf16.",
    )
    p_srv.add_argument(
        "--lossless-bf16",
        type=str,
        default=os.environ.get("TMMU_LOSSLESS_BF16", "off"),
        choices=["off", "core", "lm_head", "all"],
        help="Bit-exact lossless BF16 exponent compression ('GPU zram', ~31-33%% VRAM savings, 0 bit diffs) for unquantized BF16 linears (default: off).",
    )
    p_srv.add_argument(
        "--l1-mixed-q4-layers",
        type=str,
        default=os.environ.get("TMMU_L1_MIXED_Q4_LAYERS") or None,
        help="Sensitivity-aware per-layer UINT4/UINT3 MoE split: 'auto' (uses layer_sensitivity.json), 'top:<N>', '<N>', or '0-3,36-39'.",
    )
    p_srv.add_argument(
        "--l1-mixed-q2-layers",
        type=str,
        default=os.environ.get("TMMU_L1_MIXED_Q2_LAYERS") or None,
        help="Sensitivity-aware per-layer UINT2+RHT64 downgrade: 'auto', 'bottom:<N>', 'cos:0.985', or '10-25'.",
    )
    p_srv.add_argument(
        "--protect-rare-experts",
        dest="protect_rare_experts",
        action="store_true",
        default=None,
        help="Keep rare high-sensitivity specialist experts in lossless UINT4 L2 Pinned RAM and shield from cold-drop (default: on).",
    )
    p_srv.add_argument(
        "--no-protect-rare-experts",
        dest="protect_rare_experts",
        action="store_false",
        help="Disable rare specialist protection.",
    )
    p_srv.add_argument("--no-confidence-gated-moe", action="store_true")
    p_srv.add_argument("--auto-swap-model", action="store_true", default=_env_bool("TMMU_AUTO_SWAP_MODEL"))
    p_srv.add_argument("--max-tokens", type=int, default=DEFAULT_AGENT_MAX_TOKENS, help="Default max_tokens when omitted by client (default: 32768).")
    p_srv.add_argument("--thinking-budget", type=int, default=DEFAULT_THINKING_BUDGET, help="Default thinking token cap when reasoning is enabled (default: 6144).")
    p_srv.add_argument("--api-key", type=str, default=os.environ.get("TMMU_API_KEY") or None)
    p_srv.add_argument("--no-compile-if-missing", action="store_true", help="Do not download/compile if `--model` is not yet compiled.")
    p_srv.add_argument("--calibrate-drafter", action="store_true")
    p_srv.add_argument("--calibrate-lookahead", action="store_true")
    p_srv.add_argument(
        "--auto-calibrate-sensitivity",
        action="store_true",
        default=_env_bool("TMMU_AUTO_CALIBRATE_SENSITIVITY"),
        help="Automatically run per-layer UINT4/UINT3/UINT2 sensitivity calibration once on startup if `layer_sensitivity.json` is missing.",
    )
    p_srv.add_argument(
        "--patch",
        type=str,
        default=os.environ.get("TMMU_PATCH") or None,
        help="Optional HF repo or local path (PEFT LoRA, GGUF LoRA, or selective BF16 safetensors repo) to apply onto the cartridge before serving.",
    )
    p_srv.add_argument(
        "--patch-scale",
        type=float,
        default=float(os.environ.get("TMMU_PATCH_SCALE", "1.0")),
        help="Scaling factor for `--patch` (default: 1.0).",
    )
    p_srv.add_argument(
        "--patch-subfolder",
        type=str,
        default=os.environ.get("TMMU_PATCH_SUBFOLDER") or None,
        help="Optional subfolder or file path inside `--patch` (e.g. `lora` or `lora/model-LoRA.gguf`).",
    )
    p_srv.add_argument(
        "--patch-revision",
        type=str,
        default=os.environ.get("TMMU_PATCH_REVISION") or None,
        help="Optional Git revision/branch/commit for remote HF `--patch` repo.",
    )
    p_srv.add_argument(
        "--patch-layers",
        type=str,
        default=os.environ.get("TMMU_PATCH_LAYERS") or None,
        help="Optional layer filter for `--patch` (e.g. `18-39`).",
    )
    p_srv.add_argument(
        "--patch-modules",
        type=str,
        default=os.environ.get("TMMU_PATCH_MODULES") or None,
        help="Optional comma-separated module filter for `--patch` (e.g. `linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj`).",
    )
    p_srv.add_argument(
        "--patch-out",
        type=str,
        default=os.environ.get("TMMU_PATCH_OUT") or None,
        help="Optional explicit output directory for the cached patched cartridge (defaults to deterministic sibling next to base cartridge).",
    )
    p_srv.add_argument(
        "--patch-allow-missing",
        action="store_true",
        default=_env_bool("TMMU_PATCH_ALLOW_MISSING"),
        help="Warn and skip unmatched or routed-expert patch targets instead of failing.",
    )
    p_srv.add_argument("--fail-livez-on-error", action="store_true", default=_env_bool("TMMU_FAIL_LIVEZ_ON_ERROR"), help="Return HTTP 500 on `/livez` if bootstrap fails so K8s restarts the pod.")
    p_srv.add_argument("--fail-fast", action="store_true", default=_env_bool("TMMU_FAIL_FAST"), help="Exit process immediately if bootstrap/safety check fails.")
    p_srv.add_argument("--force", action="store_true", default=_env_bool("TMMU_FORCE"), help="Override GPU/disk pre-flight safety block.")

    # 4. `tmmu sanitize`
    p_san = sub.add_parser(
        "sanitize",
        help="Sanitize local filesystem paths in an existing `.tmmu` cartridge's `manifest.json` for Hugging Face upload.",
    )
    p_san.add_argument("cartridge_dir", type=str, help="Path to the local `.tmmu`/`.nvm` cartridge directory.")
    p_san.add_argument(
        "--source-model",
        type=str,
        default=None,
        help="Optional upstream Hugging Face repo ID to record in `manifest.json` (e.g. Qwen/Qwen4-35B-A3B).",
    )

    # 5. `tmmu calibrate-sensitivity`
    p_cal = sub.add_parser(
        "calibrate-sensitivity",
        help="Measure per-layer UINT4->UINT3+RHT64 KL-divergence sensitivity and write `layer_sensitivity.json` to a `.tmmu` cartridge.",
    )
    p_cal.add_argument("cartridge_dir", type=str, help="Path to compiled `.tmmu`/`.nvm` cartridge directory (or name inside `--checkpoints-dir`).")
    p_cal.add_argument("--checkpoints-dir", type=str, default=os.environ.get("TMMU_CHECKPOINTS_DIR", "checkpoints"))
    p_cal.add_argument("--device", type=str, default=os.environ.get("TMMU_DEVICE", "cuda:0"))
    p_cal.add_argument("--samples", type=int, default=8, help="Number of calibration prompts to evaluate (default: 8).")
    p_cal.add_argument("--seq-len", type=int, default=128, help="Max token length per calibration prompt (default: 128).")
    p_cal.add_argument("--tlb-slots", type=int, default=_env_int_opt("TMMU_TLB_SLOTS"), help="Override L1 TLB slots during calibration (auto-sized by default).")
    p_cal.add_argument("--q4-layers", type=int, default=None, help="Number of top sensitive layers to record as `recommended_q4_layers` (default: 20%% of layers).")
    p_cal.add_argument("--include-q2", action="store_true", help="Also probe UINT2+RHT64 KL-divergence & cosine per layer.")
    p_cal.add_argument("--prompts-file", type=str, default=None, help="Optional text (one prompt per line) or JSON list file of custom calibration prompts.")
    p_cal.add_argument(
        "--page-storage",
        type=str,
        default=os.environ.get("TMMU_PAGE_STORAGE") or "nvme_mmap",
        choices=["nvme_mmap", "pinned_ram", "pageable_ram"],
    )
    # 6. `tmmu patch`
    p_pat = sub.add_parser(
        "patch",
        help="Apply a lightweight LoRA (PEFT/GGUF) or selective BF16 safetensors override onto an existing `.tmmu` cartridge via zero-copy hardlink cloning.",
    )
    p_pat.add_argument("base_cartridge", type=str, help="Path or name of the base `.tmmu`/`.nvm` cartridge directory.")
    p_pat.add_argument("--patch", required=True, type=str, help="HF repo ID or local path to PEFT LoRA, GGUF LoRA, or BF16 safetensors repo.")
    p_pat.add_argument("--out", "-o", type=str, default=None, help="Output patched cartridge directory (default: deterministic sibling dir).")
    p_pat.add_argument("--checkpoints-dir", type=str, default=os.environ.get("TMMU_CHECKPOINTS_DIR", "checkpoints"))
    p_pat.add_argument("--subfolder", type=str, default=None, help="Optional subfolder or file inside `--patch` (e.g. `lora` or `lora/adapter.gguf`).")
    p_pat.add_argument("--revision", type=str, default=None, help="Optional HF repo revision/branch/commit.")
    p_pat.add_argument("--scale", type=float, default=1.0, help="LoRA scale or BF16 blend factor (default: 1.0).")
    p_pat.add_argument("--layers", type=str, default=None, help="Optional layer range filter (e.g. `18-39` or `0,2,18-39`).")
    p_pat.add_argument(
        "--target-modules",
        type=str,
        default=None,
        help="Optional comma-separated module filter (e.g. `linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj`).",
    )
    p_pat.add_argument("--in-place", action="store_true", help="Mutate `base_cartridge` in-place instead of cloning into `--out`.")
    p_pat.add_argument("--allow-missing", action="store_true", help="Warn and skip unmatched or routed-expert targets instead of raising an error.")
    p_pat.add_argument("--force", action="store_true", help="Re-apply patch even if `--out` already has matching patch provenance.")
    p_pat.add_argument("--device", type=str, default="cpu", help="Device used for requantization (`cpu` default, zero VRAM needed).")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "check":
        return _cmd_check(args)
    if args.subcommand == "compile":
        return _cmd_compile(args)
    if args.subcommand == "serve":
        return _cmd_serve(args)
    if args.subcommand == "sanitize":
        return _cmd_sanitize(args)
    if args.subcommand == "calibrate-sensitivity":
        return _cmd_calibrate_sensitivity(args)
    if args.subcommand == "patch":
        return _cmd_patch(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
