import numpy as np
import pytest

from turboquant import CPUCompressionSummary, CompressedArray, TurboQuantCPU


class FakePastKeyValues:
    def __init__(self, legacy_cache):
        self._legacy_cache = legacy_cache

    def to_legacy_cache(self):
        return self._legacy_cache


def test_cpu_wrapper_compresses_and_summarizes():
    rng = np.random.default_rng(2024)
    engine = TurboQuantCPU(bits=2, dim=16, block_size=8)
    array = rng.standard_normal((3, 16)).astype(np.float32)

    compressed = engine.compress_array(array)
    restored = engine.decompress_array(compressed)
    summary = engine.summary_for(compressed)

    assert isinstance(compressed, CompressedArray)
    assert isinstance(summary, CPUCompressionSummary)
    assert compressed.compressed_bytes < compressed.original_bytes
    assert summary.compression_ratio == compressed.compression_ratio
    assert restored.shape == array.shape
    assert restored.dtype == array.dtype
    assert np.mean((array - restored) ** 2) < 0.5


def test_huggingface_style_cache_object_round_trips():
    rng = np.random.default_rng(17)
    torch = pytest.importorskip("torch")
    engine = TurboQuantCPU(bits=3, dim=8, block_size=4)
    legacy_cache = (
        (
            rng.standard_normal((2, 8)).astype(np.float32),
            rng.standard_normal((2, 8)).astype(np.float32),
        ),
        (
            rng.standard_normal((2, 8)).astype(np.float32),
            rng.standard_normal((2, 8)).astype(np.float32),
        ),
    )
    cache = FakePastKeyValues(legacy_cache)

    compressed = engine.compress_cache(cache)
    restored = engine.decompress_cache(compressed)

    assert isinstance(compressed[0][0], CompressedArray)
    assert isinstance(compressed[1][1], CompressedArray)
    assert restored[0][0].shape == legacy_cache[0][0].shape
    assert restored[1][1].shape == legacy_cache[1][1].shape
    restored_array = restored[0][0].detach().cpu().numpy() if torch.is_tensor(restored[0][0]) else np.asarray(restored[0][0])
    assert np.mean((legacy_cache[0][0] - restored_array) ** 2) < 1.0
