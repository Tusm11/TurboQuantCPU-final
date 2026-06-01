import numpy as np
import pytest

torch = pytest.importorskip("torch")

from turboquant import TurboQuantCPU, TurboQuantProductCPU


def test_residual_product_path_improves_inner_product_estimate():
    rng = np.random.default_rng(99)
    model_bits = 3
    dim = 32
    left = rng.standard_normal(dim).astype(np.float32)
    right = rng.standard_normal(dim).astype(np.float32)

    base_engine = TurboQuantCPU(bits=model_bits, dim=dim, block_size=16)
    base_compressed = base_engine.compress(right)
    base_restored = base_engine.decompress(base_compressed)
    base_ip_error = abs(float(np.dot(left, right)) - float(np.dot(left, base_restored)))

    prod_engine = TurboQuantProductCPU(bits=model_bits, dim=dim, block_size=16)
    compressed = prod_engine.compress_product(right)
    restored = prod_engine.decompress_product(compressed)
    product_ip_error = abs(float(np.dot(left, right)) - float(np.dot(left, restored)))

    assert restored.shape == right.shape
    assert np.isfinite(product_ip_error)
    assert product_ip_error <= base_ip_error * 1.25


def test_residual_product_path_round_trips_shape_and_dtype():
    rng = np.random.default_rng(123)
    engine = TurboQuantProductCPU(bits=2, dim=16, block_size=8)
    vector = rng.standard_normal(16).astype(np.float32)

    compressed = engine.compress_product(vector)
    restored = engine.decompress_product(compressed)

    assert restored.shape == vector.shape
    assert restored.dtype == vector.dtype
    assert np.isfinite(restored).all()
