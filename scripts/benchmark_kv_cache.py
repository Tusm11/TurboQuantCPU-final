"""Run a KV-cache compression benchmark on a Hugging Face causal LM."""

from __future__ import annotations

import argparse
import os

import numpy as np

from turboquant import TorchCacheAdapter, TurboQuantEngine
from turboquant.evaluation import (
    cache_to_legacy_tuple,
    current_process_rss_bytes,
    force_gc,
    rebuild_transformers_cache,
    tree_nbytes,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark TurboQuant on a causal LM KV cache")
    parser.add_argument("--model", default=os.getenv("TURBOQUANT_MODEL", "sshleifer/tiny-gpt2"))
    parser.add_argument(
        "--prompt",
        default=os.getenv(
            "TURBOQUANT_PROMPT",
            "TurboQuant CPU compresses KV cache without breaking generation.",
        ),
    )
    parser.add_argument("--bits", type=int, default=int(os.getenv("TURBOQUANT_BITS", "3")))
    parser.add_argument(
        "--block-size",
        type=int,
        default=int(os.getenv("TURBOQUANT_BLOCK_SIZE", "0")),
        help="Set to 0 to disable blockwise rotation.",
    )
    parser.add_argument(
        "--max-logit-diff",
        type=float,
        default=float(os.getenv("TURBOQUANT_MAX_LOGIT_DIFF", "0.75")),
    )
    return parser


def _prepare_inputs(tokenizer, prompt: str):
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if isinstance(encoded, dict):
            return encoded
        return {"input_ids": encoded}
    return tokenizer(prompt, return_tensors="pt")


def _cache_head_dim(cache):
    if hasattr(cache, "layers") and cache.layers:
        for layer in cache.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                return int(layer.keys.shape[-1])
    if isinstance(cache, tuple) and cache:
        return int(cache[0][0].shape[-1])
    raise TypeError("Could not infer head dimension from cache")


def _is_large_windows_model(model_name: str) -> bool:
    if os.getenv("TURBOQUANT_FORCE_LARGE_MODEL") == "1":
        return False
    if os.name != "nt":
        return False
    lowered = model_name.lower()
    return "qwen" in lowered or "7b" in lowered or "13b" in lowered


def main() -> int:
    args = build_parser().parse_args()
    os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "false")

    if _is_large_windows_model(args.model):
        raise SystemExit(
            "Skipping large Windows model load; set TURBOQUANT_FORCE_LARGE_MODEL=1 "
            "if you want to try it at your own risk."
        )

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - runtime dependency path
        raise SystemExit(f"Missing dependency: {exc}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.eval()

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = _prepare_inputs(tokenizer, args.prompt)

    with torch.no_grad():
        baseline = model(**inputs, use_cache=True, return_dict=True)

    reference_cache = baseline.past_key_values
    if reference_cache is None:
        raise SystemExit("Model did not return past_key_values")

    legacy_cache = cache_to_legacy_tuple(reference_cache)
    head_dim = _cache_head_dim(reference_cache)
    block_size = args.block_size if args.block_size > 0 else None
    engine = TurboQuantEngine(
        bits=args.bits,
        dim=head_dim,
        block_size=block_size,
        cache_adapter=TorchCacheAdapter(),
    )

    force_gc()
    rss_before = current_process_rss_bytes()
    compressed_cache = engine.compress_cache(legacy_cache)
    rss_after_compress = current_process_rss_bytes()
    restored_cache = engine.decompress_cache(compressed_cache)
    rebuilt_cache = rebuild_transformers_cache(restored_cache, reference_cache, model)
    rss_after_restore = current_process_rss_bytes()

    original_bytes = tree_nbytes(legacy_cache)
    compressed_bytes = tree_nbytes(compressed_cache)

    next_token = inputs["input_ids"][:, -1:]
    with torch.no_grad():
        baseline_next = model(
            input_ids=next_token,
            past_key_values=reference_cache,
            use_cache=True,
            return_dict=True,
        )
        restored_next = model(
            input_ids=next_token,
            past_key_values=rebuilt_cache,
            use_cache=True,
            return_dict=True,
        )

    logits_delta = torch.abs(baseline_next.logits - restored_next.logits)
    max_logit_diff = float(torch.max(logits_delta).item())
    mean_logit_diff = float(torch.mean(logits_delta).item())

    print(f"model={args.model}")
    print(f"prompt_chars={len(args.prompt)}")
    print(f"bits={args.bits}")
    print(f"head_dim={head_dim}")
    print(f"original_cache_bytes={original_bytes}")
    print(f"compressed_cache_bytes={compressed_bytes}")
    print(f"compression_ratio={original_bytes / compressed_bytes:.2f}x")
    print(f"rss_before_bytes={rss_before}")
    print(f"rss_after_compress_bytes={rss_after_compress}")
    print(f"rss_after_restore_bytes={rss_after_restore}")
    print(f"max_logit_diff={max_logit_diff:.6f}")
    print(f"mean_logit_diff={mean_logit_diff:.6f}")

    if not np.isfinite(max_logit_diff):
        raise SystemExit("Logit delta was not finite")
    if max_logit_diff > args.max_logit_diff:
        raise SystemExit(
            f"Logit delta {max_logit_diff:.6f} exceeded threshold {args.max_logit_diff:.6f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
