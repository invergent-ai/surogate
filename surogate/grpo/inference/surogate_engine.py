"""Serve GRPO rollouts from this repository's own engine.

The orchestrator talks to an inference server over HTTP and nothing else: the
OpenAI chat surface for the rollouts, `/tokenize` and `/v1/chat/completions/tokens`
for stitching a multi-turn trajectory, and `/load_lora_adapter` for the adapter the
trainer writes after every step. Our engine speaks all of them, so swapping the
backend is a matter of translating the config into its flags and handing the
process over.

`execv` rather than a subprocess: `split.py` puts this child in its own process
group and reaps that group on shutdown, so the engine must *be* this process
rather than hide behind it -- otherwise the wrapper dies and the engine is what
gets left holding the GPU.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from surogate.core.config.grpo_inference_config import SERVING_OFFLOAD_FIELDS, GRPOInferenceConfig


def _cli() -> str:
    """The `surogate` entry point, which converts a checkpoint before serving it.

    The engine binary itself takes a built `.sinfer` artifact; the CLI is what turns
    a HuggingFace directory or a GGUF into one first, and caches the result.
    """
    candidate = Path(sys.executable).with_name("surogate")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("surogate")
    if found is None:
        raise RuntimeError(
            "the surogate CLI is not on PATH and is not beside this interpreter; "
            "the surogate inference backend needs it to build and serve the artifact"
        )
    return found


def build_argv(config: GRPOInferenceConfig) -> list[str]:
    """The engine command line this config asks for. Separated so a test can read it
    without starting a server."""
    if not config.model:
        raise ValueError("the surogate inference backend needs `model` set")
    argv: list[str] = [_cli(), "serve", str(config.model)]

    # The orchestrator asserts that /v1/models lists the name it was configured
    # with, and that name is the checkpoint's -- not the identity our artifact
    # carries. Serve under the name the caller already uses.
    argv += ["--served-model-name", str(config.model)]
    if config.port is not None:
        argv += ["--port", str(config.port)]
    if config.host:
        argv += ["--host", str(config.host)]
    if config.max_model_len is not None:
        argv += ["--max-model-len", str(config.max_model_len)]
    if config.max_num_seqs is not None:
        argv += ["--max-num-seqs", str(config.max_num_seqs)]
    # Admission, not throughput; sized in `grpo/utils/capacity.py`.
    if config.max_pending_requests is not None:
        argv += ["--max-pending-requests", str(config.max_pending_requests)]
    if config.pending_timeout_ms is not None:
        argv += ["--pending-timeout-ms", str(config.pending_timeout_ms)]
    if config.adapter_update_timeout_ms is not None:
        argv += ["--adapter-update-timeout-ms", str(config.adapter_update_timeout_ms)]
    for name in SERVING_OFFLOAD_FIELDS:
        value = getattr(config, name)
        if value is not None:
            argv += ["--" + name.replace("_", "-"), str(value)]
    # Size the KV cache from free memory rather than leaving it at its default.
    #
    # A rollout step issues every sequence at once and each may run to the full
    # context, so the cache is what decides how many actually run together. Left at
    # the default the engine held one 2048-token sequence: it admitted one request,
    # queued the rest, and ran with 29 GiB free and a decode batch of 1. Sizing it
    # from what is free took the same run from 13.6-25.3s per step to 3.2-4.9s.
    argv += ["--kv-capacity", "auto"]
    # `--kv-dtype` is the `--generate` spelling; server mode refuses it and exits 2.
    if config.kv_cache_dtype:
        argv += ["--kv-cache-dtype", str(config.kv_cache_dtype)]
    if config.enable_lora:
        argv += ["--enable-lora"]
        if config.max_loras is not None:
            argv += ["--max-loras", str(config.max_loras)]
        if config.max_lora_rank is not None:
            argv += ["--max-lora-rank", str(config.max_lora_rank)]
    # See ``GRPOInferenceConfig`` for what these are for. Order is not
    # significant -- the engine parses its flags in a loop, and its parser
    # already defaults to ``qwen3_xml``, so the gate alone is valid.
    if config.tool_call_parser:
        argv += ["--tool-call-parser", config.tool_call_parser]
    if config.enable_auto_tool_choice:
        argv += ["--enable-auto-tool-choice"]
    if config.vision:
        argv += ["--vision"]
    if config.seed is not None:
        argv += ["--seed", str(config.seed)]
    # Rollout Routing Replay. The engine refuses capture with speculative decoding (no --spec is passed
    # here) or across pipeline stages, and does so after execv, so tp > 1 is refused before launch.
    if config.capture_routing:
        if config.tp > 1:
            raise ValueError(
                f"capture_routing runs on a single-stage engine; tp ({config.tp}) splits the model into pipeline "
                "stages (use dp for more GPUs)"
            )
        argv += ["--capture-routing"]

    argv += _placement(config)
    return argv


def _placement(config: GRPOInferenceConfig) -> list[str]:
    """The devices the engine runs on, from `dp` and `tp`.

    split.py gives this child its own CUDA_VISIBLE_DEVICES holding exactly
    `dp * tp` cards, so they are 0..N-1 here. A single card is `--device 0`. More
    than one is `--devices`: as `tp` the engine splits the model's layers across
    them, one pipeline stage per card; with `--data-parallel` (`dp`) it loads a
    whole replica on each and spreads requests over them behind the one model id.
    Every replica takes the adapter the trainer posts to `/load_lora_adapter`.

    Passing `--device 0` whatever the count served from one card and left the
    others idle.
    """
    gpus = config.dp * config.tp
    if gpus == 1:
        return ["--device", "0"]
    argv = ["--devices", ",".join(str(i) for i in range(gpus))]
    if config.dp > 1:
        argv += ["--data-parallel"]
    return argv


def server(config: GRPOInferenceConfig) -> None:
    argv = build_argv(config)
    print(f"surogate-engine backend: {' '.join(argv)}", flush=True)
    os.execv(argv[0], argv)
