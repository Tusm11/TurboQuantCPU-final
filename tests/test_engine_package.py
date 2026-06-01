import numpy as np

from turboquant import CompressedArray, NumpyCacheAdapter, TurboQuantEngine
from turboquant.packing import pack_indices, packed_byte_count, unpack_indices


def test_bit_packing_round_trip():
    indices = np.array([0, 1, 3, 2, 1, 0, 3, 2, 1], dtype=np.uint8)
    payload = pack_indices(indices, bits=2)
    restored = unpack_indices(payload, bits=2, length=len(indices))

    assert len(payload) == packed_byte_count(len(indices), bits=2)
    assert np.array_equal(restored, indices)


def test_engine_compresses_and_round_trips_vectors():
    rng = np.random.default_rng(123)
    engine = TurboQuantEngine(bits=2, dim=32, block_size=16)
    array = rng.standard_normal((4, 32)).astype(np.float32)

    compressed = engine.compress(array)
    restored = engine.decompress(compressed)

    assert isinstance(compressed, CompressedArray)
    assert compressed.compressed_bytes < compressed.original_bytes
    assert restored.shape == array.shape
    assert restored.dtype == array.dtype
    assert np.mean((array - restored) ** 2) < 0.5


def test_cache_adapter_handles_nested_structures():
    rng = np.random.default_rng(321)
    engine = TurboQuantEngine(bits=3, dim=16, block_size=8, cache_adapter=NumpyCacheAdapter())
    cache = {
        "k": rng.standard_normal((2, 4, 16)).astype(np.float32),
        "v": [rng.standard_normal((2, 4, 16)).astype(np.float32)],
    }

    compressed = engine.compress_cache(cache)
    restored = engine.decompress_cache(compressed)

    assert isinstance(compressed["k"], CompressedArray)
    assert restored["k"].shape == cache["k"].shape
    assert restored["v"][0].shape == cache["v"][0].shape
    assert np.mean((cache["k"] - restored["k"]) ** 2) < 1.0
