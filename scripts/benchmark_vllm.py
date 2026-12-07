"""Measure prefill and decode throughput for one pinned pool model on CUDA, and derive prices.

Run on a Linux host with NVIDIA CUDA and the optional vLLM dependency installed.
The script does not download data or infer GPU pricing; pass a verified hourly rate.

For each concurrency level (requests submitted together):

- prefill pass: requests with ``max_tokens=1`` (almost only prefill).
- decode pass: requests that generate exactly ``--output-tokens`` (``ignore_eos``), so every
  model produces the same length.

Both passes satisfy ``wall = input / prefill_tps + output / decode_tps``; the two equations are
solved together, so neither rate absorbs the time of the other phase.

Each prompt starts with a unique id and prefix caching is off, so prefill is not served from
cache. Prices use ``routedata.pricing.derive_selfhost_prices``: the cost of a request is
``input / prefill tok/s + output / decode tok/s`` seconds of GPU. The headline figures (top-level
``prefill_tokens_per_second``, ``decode_tokens_per_second`` and prices) are those of the highest
concurrency level, the load of a busy server.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate.backends import GenRequest, VLLMBackend
from routedata.pricing import derive_selfhost_prices, scale_prices

DEFAULT_POOL = ROOT / "configs" / "pool_openweights.yaml"

# main() inicializa CUDA (torch.cuda.is_available) antes de crear el motor de vLLM; con el
# arranque por defecto (fork) el subproceso del motor no puede reinicializar CUDA.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

FILLER = "Explain the key idea, assumptions, and limitations of this topic clearly. "


def _build_prompt(tokenizer: Any, target_tokens: int, prefix: str = "") -> str:
    """Prompt of exactly ``target_tokens`` tokens (before the chat template)."""
    text = prefix + FILLER
    while len(tokenizer.encode(text)) < target_tokens:
        text += FILLER
    token_ids = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(token_ids)


def _build_prompts(tokenizer: Any, target_tokens: int, n: int, start: int = 0) -> list[str]:
    """``n`` distinct prompts: a unique id at the start defeats prefix caching."""
    return [_build_prompt(tokenizer, target_tokens, prefix=f"[{start + i}] ") for i in range(n)]


def _run(backend: Any, prompts: list[str], max_tokens: int, ignore_eos: bool, thinking, seed: int):
    """Submit all prompts together; return (input tokens, output tokens, wall seconds)."""
    reqs = [
        GenRequest(
            messages=[{"role": "user", "content": p}],
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=seed + i,
            enable_thinking=thinking,
            ignore_eos=ignore_eos,
        )
        for i, p in enumerate(prompts)
    ]
    started = time.perf_counter()
    results = backend.generate(reqs)
    wall = time.perf_counter() - started
    return sum(r.in_tokens for r in results), sum(r.out_tokens for r in results), wall


def measure_level(
    backend: Any,
    tokenizer: Any,
    concurrency: int,
    rounds: int,
    input_tokens: int,
    output_tokens: int,
    thinking,
    seed: int,
    next_id: int,
) -> tuple[dict, int]:
    """Prefill and decode throughput with ``concurrency`` requests in flight, ``rounds`` times."""
    p_in = p_out = p_wall = 0.0
    d_in = d_out = d_wall = 0.0
    for _ in range(rounds):
        prompts = _build_prompts(tokenizer, input_tokens, concurrency, start=next_id)
        next_id += concurrency
        tin, tout, wall = _run(backend, prompts, 1, False, thinking, seed)
        p_in += tin
        p_out += tout
        p_wall += wall
        prompts = _build_prompts(tokenizer, input_tokens, concurrency, start=next_id)
        next_id += concurrency
        tin, tout, wall = _run(backend, prompts, output_tokens, True, thinking, seed)
        d_in += tin
        d_out += tout
        d_wall += wall
    # p_in·a + p_out·b = p_wall ; d_in·a + d_out·b = d_wall   (a = s/token de prefill, b = de decode)
    det = p_in * d_out - p_out * d_in
    a = (p_wall * d_out - p_out * d_wall) / det if det else 0.0
    b = (p_in * d_wall - d_in * p_wall) / det if det else 0.0
    if a <= 0 or b <= 0:
        raise RuntimeError(f"concurrencia {concurrency}: no se pudieron separar prefill y decode")
    return {
        "concurrency": concurrency,
        "rounds": rounds,
        "prefill_input_tokens": int(p_in),
        "prefill_wall_seconds": p_wall,
        "prefill_output_tokens": int(p_out),
        "prefill_tokens_per_second": 1.0 / a,
        "decode_input_tokens": int(d_in),
        "decode_output_tokens": int(d_out),
        "decode_wall_seconds": d_wall,
        "decode_tokens_per_second": 1.0 / b,
        "output_tokens_per_request": d_out / (rounds * concurrency),
    }, next_id


def _prices(level: dict, usd_h: float, n_gpus: int, utilization: float) -> dict:
    p = derive_selfhost_prices(
        gpu_usd_per_hour=usd_h,
        n_gpus=n_gpus,
        decode_tok_per_s=level["decode_tokens_per_second"],
        prefill_tok_per_s=level["prefill_tokens_per_second"],
        utilization=utilization,
    )
    lo, hi = scale_prices(p, 0.5), scale_prices(p, 1.5)
    return {
        "usd_per_million_input_tokens": p.usd_per_mtok_in,
        "usd_per_million_output_tokens": p.usd_per_mtok_out,
        "scenarios_minus_50_percent": {"input": lo.usd_per_mtok_in, "output": lo.usd_per_mtok_out},
        "scenarios_plus_50_percent": {"input": hi.usd_per_mtok_in, "output": hi.usd_per_mtok_out},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Exact model key from configs/pool_openweights.yaml")
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument(
        "--concurrency", default="8,64,256", help="comma-separated levels of requests in flight"
    )
    parser.add_argument("--rounds", type=int, default=3, help="repetitions per level and phase")
    parser.add_argument("--warmup", type=int, default=8, help="warm-up requests (not measured)")
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-usd-hour", type=float, required=True, help="Verified cost per GPU-hour")
    parser.add_argument(
        "--gpu-price-source", required=True, help="Provider invoice/rate-card URL or reference"
    )
    parser.add_argument("--utilization", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "phase0" / "throughput.jsonl")
    args = parser.parse_args(argv)

    try:
        levels = sorted({int(c) for c in args.concurrency.split(",")})
    except ValueError:
        parser.error("--concurrency: lista de enteros separados por comas")
    if min([*levels, args.rounds, args.input_tokens, args.output_tokens]) <= 0 or args.warmup < 0:
        parser.error(
            "concurrency, rounds, input-tokens y output-tokens deben ser positivos; warmup no negativo"
        )
    if args.input_tokens + args.output_tokens + 64 > args.max_model_len:
        parser.error("input-tokens + output-tokens (+ plantilla de chat) no caben en max-model-len")
    if args.gpu_usd_hour <= 0 or not 0 < args.utilization <= 1:
        parser.error("gpu-usd-hour debe ser > 0 y utilization debe estar en (0, 1]")
    if platform.system() != "Linux":
        raise SystemExit(
            f"El benchmark de vLLM requiere Linux con NVIDIA/CUDA; sistema detectado: {platform.system()}."
        )

    try:
        import torch
    except ImportError as error:
        raise SystemExit("Falta PyTorch; instale el stack CUDA compatible con la versión de vLLM.") from error
    if not torch.cuda.is_available():
        raise SystemExit("Fase 0 requiere CUDA/NVIDIA para vLLM; no hay dispositivo CUDA disponible.")

    pool = yaml.safe_load(args.pool.read_text())
    try:
        spec = pool["models"][args.model]
        revision = spec["revision"]
        tensor_parallel_size = int(spec.get("tp", 1))
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Modelo o configuración inválidos en {args.pool}: {args.model}") from error
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise SystemExit(f"La revisión de {args.model} no es un SHA de commit fijado: {revision}")
    if torch.cuda.device_count() < tensor_parallel_size:
        raise SystemExit(
            f"{args.model} requiere TP={tensor_parallel_size}, pero solo hay "
            f"{torch.cuda.device_count()} GPU(s) CUDA visibles."
        )

    model_load_started = time.perf_counter()
    backend = VLLMBackend(
        model=args.model,
        revision=revision,
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        enable_prefix_caching=False,  # que el prefill se calcule de verdad
    )
    model_load_seconds = time.perf_counter() - model_load_started
    tok = backend.tok
    thinking = True if spec.get("thinking", False) else None

    next_id = 0
    if args.warmup:
        warm = _build_prompts(tok, args.input_tokens, args.warmup, start=next_id)
        next_id += args.warmup
        _run(backend, warm, args.output_tokens, True, thinking, args.seed)

    measured = []
    for c in levels:
        level, next_id = measure_level(
            backend, tok, c, args.rounds, args.input_tokens, args.output_tokens, thinking, args.seed, next_id
        )
        level["prices"] = _prices(level, args.gpu_usd_hour, tensor_parallel_size, args.utilization)
        measured.append(level)
        print(
            f"concurrencia {c:4d}: prefill {level['prefill_tokens_per_second']:9.0f} tok/s  "
            f"decode {level['decode_tokens_per_second']:8.0f} tok/s",
            flush=True,
        )
    head = measured[-1]

    gpu_names = [torch.cuda.get_device_name(index) for index in range(tensor_parallel_size)]
    record = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "method": "v2: prefill (max_tokens=1) y decode (ignore_eos) por separado, por concurrencia",
        "model": args.model,
        "revision": revision,
        "thinking": bool(spec.get("thinking", False)),
        "hardware": gpu_names,
        "gpu_count": tensor_parallel_size,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "vllm": importlib.metadata.version("vllm"),
        "benchmark": {
            "input_tokens": args.input_tokens,
            "output_tokens": args.output_tokens,
            "warmup_requests": args.warmup,
            "rounds": args.rounds,
            "model_load_seconds": model_load_seconds,
            "headline_concurrency": head["concurrency"],
            "prefill_tokens_per_second": head["prefill_tokens_per_second"],
            "decode_tokens_per_second": head["decode_tokens_per_second"],
            "levels": measured,
        },
        "gpu_cost": {
            "usd_per_gpu_hour": args.gpu_usd_hour,
            "source": args.gpu_price_source,
            "utilization": args.utilization,
            **head["prices"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"\nResultado añadido a: {args.output}")


if __name__ == "__main__":
    main()
