"""CLI for TurboQuant."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence
from time import perf_counter

import numpy as np

from .adapters import NumpyCacheAdapter
from .engine import TurboQuantEngine
from . import __version__ as package_version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="turboquant", description="TurboQuant CPU tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="Show package and engine information")
    info.add_argument("--bits", type=int, default=2)
    info.add_argument("--dim", type=int, default=768)
    info.add_argument("--block-size", type=int, default=256)

    benchmark = subparsers.add_parser("benchmark", help="Run a synthetic compression benchmark")
    benchmark.add_argument("--bits", type=int, default=2)
    benchmark.add_argument("--dim", type=int, default=768)
    benchmark.add_argument("--vectors", type=int, default=256)
    benchmark.add_argument("--block-size", type=int, default=256)
    benchmark.add_argument("--seed", type=int, default=1234)

    self_test = subparsers.add_parser("self-test", help="Run a fast package smoke test")
    self_test.add_argument("--seed", type=int, default=1234)

    return parser


def run_info(bits: int, dim: int, block_size: int) -> int:
    engine = TurboQuantEngine(bits=bits, dim=dim, block_size=block_size)
    print(f"turboquant {package_version}")
    print(f"bits={engine.bits} dim={engine.dim} block_size={engine.block_size}")
    print(f"compression_ratio={engine.quantizer.get_compression_ratio():.2f}x")
    return 0


def run_benchmark(bits: int, dim: int, vectors: int, block_size: int, seed: int) -> int:
    rng = np.random.default_rng(seed)
    engine = TurboQuantEngine(bits=bits, dim=dim, block_size=block_size, cache_adapter=NumpyCacheAdapter())
    array = rng.standard_normal((vectors, dim)).astype(np.float32)

    start = perf_counter()
    compressed = engine.compress(array)
    compress_time = perf_counter() - start

    start = perf_counter()
    restored = engine.decompress(compressed)
    decompress_time = perf_counter() - start

    mse = float(np.mean((array - restored) ** 2))

    print(f"vectors={vectors} dim={dim} bits={bits} block_size={block_size}")
    print(f"original_bytes={compressed.original_bytes}")
    print(f"compressed_bytes={compressed.compressed_bytes}")
    print(f"compression_ratio={compressed.compression_ratio:.2f}x")
    print(f"mse={mse:.6f}")
    print(f"compress_time_s={compress_time:.4f}")
    print(f"decompress_time_s={decompress_time:.4f}")
    return 0


def run_self_test(seed: int) -> int:
    rng = np.random.default_rng(seed)
    engine = TurboQuantEngine(bits=2, dim=16, block_size=8, cache_adapter=NumpyCacheAdapter())

    vector = rng.standard_normal(16).astype(np.float32)
    packed = engine.compress(vector)
    restored = engine.decompress(packed)
    mse = float(np.mean((vector - restored) ** 2))

    nested_cache = {
        "k": rng.standard_normal((2, 4, 16)).astype(np.float32),
        "v": [rng.standard_normal((2, 4, 16)).astype(np.float32)],
    }
    compressed_cache = engine.compress_cache(nested_cache)
    restored_cache = engine.decompress_cache(compressed_cache)

    assert packed.compressed_bytes < packed.original_bytes, "compression did not reduce bytes"
    assert restored.shape == vector.shape
    assert mse >= 0.0
    assert restored_cache["k"].shape == nested_cache["k"].shape
    assert restored_cache["v"][0].shape == nested_cache["v"][0].shape

    print("self-test: PASS")
    print(f"vector_mse={mse:.6f}")
    print(f"packed_ratio={packed.compression_ratio:.2f}x")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return run_info(args.bits, args.dim, args.block_size)
    if args.command == "benchmark":
        return run_benchmark(args.bits, args.dim, args.vectors, args.block_size, args.seed)
    if args.command == "self-test":
        return run_self_test(args.seed)

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
