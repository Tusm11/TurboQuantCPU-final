import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant import TorchCacheAdapter, TurboQuantEngine
from turboquant.evaluation import cache_to_legacy_tuple, rebuild_transformers_cache, tree_nbytes


MODEL_NAME = os.getenv("TURBOQUANT_MODEL", "sshleifer/tiny-gpt2")
PROMPT = os.getenv(
    "TURBOQUANT_PROMPT",
    "TurboQuant CPU compresses KV cache without breaking generation.",
)
BITS = int(os.getenv("TURBOQUANT_BITS", "3"))
BLOCK_SIZE = os.getenv("TURBOQUANT_BLOCK_SIZE")
MAX_LOGIT_DIFF = float(os.getenv("TURBOQUANT_MAX_LOGIT_DIFF", "0.75"))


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


@pytest.mark.skipif(
    os.getenv("TURBOQUANT_RUN_MODEL_TESTS") != "1",
    reason="set TURBOQUANT_RUN_MODEL_TESTS=1 to run the real model KV-cache test",
)
def test_transformers_kv_cache_round_trip_and_logits():
    os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "false")

    if _is_large_windows_model(MODEL_NAME):
        pytest.skip(
            "Skipping large Windows model load; set TURBOQUANT_FORCE_LARGE_MODEL=1 "
            "if you want to try it at your own risk."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.eval()

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": PROMPT}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if isinstance(inputs, torch.Tensor):
            inputs = {"input_ids": inputs}
    else:
        inputs = tokenizer(PROMPT, return_tensors="pt")

    with torch.no_grad():
        baseline_outputs = model(**inputs, use_cache=True, return_dict=True)

    reference_cache = baseline_outputs.past_key_values
    assert reference_cache is not None

    legacy_cache = cache_to_legacy_tuple(reference_cache)
    head_dim = _cache_head_dim(reference_cache)
    block_size = int(BLOCK_SIZE) if BLOCK_SIZE else None
    engine = TurboQuantEngine(
        bits=BITS,
        dim=head_dim,
        block_size=block_size,
        cache_adapter=TorchCacheAdapter(),
    )

    compressed_cache = engine.compress_cache(legacy_cache)
    restored_cache = engine.decompress_cache(compressed_cache)
    rebuilt_cache = rebuild_transformers_cache(restored_cache, reference_cache, model)

    original_bytes = tree_nbytes(legacy_cache)
    compressed_bytes = tree_nbytes(compressed_cache)

    assert compressed_bytes < original_bytes
    assert len(restored_cache) == len(legacy_cache)
    assert restored_cache[0][0].shape == legacy_cache[0][0].shape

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
    max_diff = float(torch.max(logits_delta).item())
    mean_diff = float(torch.mean(logits_delta).item())

    print(f"model={MODEL_NAME}")
    print(f"bits={BITS}")
    print(f"head_dim={head_dim}")
    print(f"original_bytes={original_bytes}")
    print(f"compressed_bytes={compressed_bytes}")
    print(f"compression_ratio={original_bytes / compressed_bytes:.2f}x")
    print(f"max_logit_diff={max_diff:.6f}")
    print(f"mean_logit_diff={mean_diff:.6f}")

    assert np.isfinite(max_diff)
    assert max_diff <= MAX_LOGIT_DIFF
