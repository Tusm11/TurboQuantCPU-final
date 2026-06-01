# TurboQuant CPU

TurboQuant CPU is a Python package for TurboQuant-style CPU compression of vectors and cache-like tensors.

It now includes:
- a byte-packed compression engine
- a clean `TurboQuantEngine` API
- a CPU-first `TurboQuantCPU` wrapper for model-oriented workflows
- tensor wrappers that can compress model weights, buffers, and KV-cache tensors
- recursive cache adapters for numpy and optional torch tensors
- a CLI for smoke tests and synthetic benchmarks
- backward-compatible exports under `turboquant_cpu`

## Install

```bash
pip install turboquant
```

## Quick Start

```python
import numpy as np
from turboquant import TurboQuantCPU

engine = TurboQuantCPU(bits=2, dim=768, block_size=256)
x = np.random.randn(768).astype(np.float32)

compressed = engine.compress(x)
x_hat = engine.decompress(compressed)

print(compressed.compression_ratio)
```

## CLI

```bash
turboquant info
turboquant self-test
turboquant benchmark --bits 2 --dim 768 --vectors 256
```

## What Is Implemented

- rotation-based scalar quantization for 1-bit, 2-bit, and 3-bit payloads
- compact bit packing so compressed payloads are smaller than float32 storage
- recursive compression and decompression for nested cache-like structures
- optional torch adapter for tensor-backed runtime payloads
- compatibility exports from the legacy `turboquant_cpu` package path

## What Still Needs Real-Model Validation

- integration with specific inference runtimes
- real KV-cache hooks for each engine
- model-by-model validation on local open-source SLMs
- memory and latency measurements on generation workloads

## API

### `TurboQuantEngine(bits=2, dim=768, block_size=None)`

Methods:
- `encode(x)` and `decode(indices)` for low-level vector quantization
- `compress(array, axis=-1)` to produce a packed `CompressedArray`
- `decompress(compressed)` to restore a packed payload
- `compress_cache(cache)` and `decompress_cache(cache)` for nested structures

### `TurboQuantCPU(bits=2, dim=768, block_size=None)`

CPU-first wrapper around `TurboQuantEngine`:
- uses a Hugging Face-friendly cache adapter by default
- exposes `compress_array`, `decompress_array`, `summary_for`
- exposes `compress_tensor`, `decompress_tensor`, `compress_state_dict`, and `load_compressed_state`
- is the recommended entry point for CPU model workflows

### `CompressedArray`

Packed payload metadata returned by `TurboQuantEngine.compress`:
- original shape
- axis used for compression
- bit-width
- original and compressed byte counts
- compression ratio

## Tests

Run the fast smoke tests:

```bash
pytest
```

Or use the CLI self-test:

```bash
turboquant self-test
```

## Proof Runs

Real-model KV-cache test:

```bash
pip install .[transformers]
set TURBOQUANT_RUN_MODEL_TESTS=1
set TURBOQUANT_MODEL=sshleifer/tiny-gpt2
pytest tests/test_kv_cache_transformers.py -q
```

KV-cache benchmark:

```bash
python scripts/benchmark_kv_cache.py --model sshleifer/tiny-gpt2 --bits 3
```

## Project Layout

```text
turboquant/
  __init__.py
  __main__.py
  adapters.py
  cli.py
  engine.py
  packing.py

turboquant_cpu/
  __init__.py
  codebooks.py
  quantizer.py
  rotation.py
  structured_rotation.py
  torch_quantizer.py
```

## Notes

- The package name is now `turboquant`.
- The legacy `turboquant_cpu` import path is kept for compatibility.
- The real-model proof step still depends on the model/runtime you want to target.
