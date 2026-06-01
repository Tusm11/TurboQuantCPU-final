"""Package-ready TurboQuant engine and compressed payload types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from turboquant_cpu.quantizer import TurboQuant as VectorTurboQuant

from .packing import pack_indices, packed_byte_count, unpack_indices


@dataclass(frozen=True)
class CompressedArray:
    """Compressed representation of an ndarray."""

    payload: bytes
    shape: Tuple[int, ...]
    axis: int
    bits: int
    dim: int
    block_size: Optional[int]
    seed: Optional[int]
    dtype: str
    original_bytes: int
    compressed_bytes: int
    num_vectors: int

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0:
            return float("inf")
        return self.original_bytes / self.compressed_bytes


@dataclass(frozen=True)
class CompressedTensor:
    """Compressed representation of an arbitrary-shaped tensor."""

    payload: CompressedArray
    shape: Tuple[int, ...]
    dtype: str
    original_length: int
    pad_length: int

    @property
    def original_bytes(self) -> int:
        return self.payload.original_bytes

    @property
    def compressed_bytes(self) -> int:
        return self.payload.compressed_bytes

    @property
    def compression_ratio(self) -> float:
        return self.payload.compression_ratio


class TurboQuantEngine:
    """High-level engine for vector and cache compression."""

    def __init__(
        self,
        bits: int = 2,
        dim: int = 768,
        block_size: Optional[int] = None,
        seed: Optional[int] = 42,
        cache_adapter: Optional[Any] = None,
    ) -> None:
        self.quantizer = VectorTurboQuant(bits=bits, dim=dim, block_size=block_size, seed=seed)
        self.bits = bits
        self.dim = dim
        self.block_size = block_size
        self.seed = seed
        self.cache_adapter = cache_adapter

    def encode(self, vector: np.ndarray) -> np.ndarray:
        return self.quantizer.encode(np.asarray(vector))

    def decode(self, indices: np.ndarray) -> np.ndarray:
        return self.quantizer.decode(np.asarray(indices))

    def compress(self, array: np.ndarray, axis: int = -1) -> CompressedArray:
        values = np.asarray(array)
        if values.ndim == 0:
            raise ValueError("array must have at least one dimension")

        axis = axis % values.ndim
        moved = np.moveaxis(values, axis, -1)
        if moved.shape[-1] != self.dim:
            raise ValueError(
                f"compression axis has dimension {moved.shape[-1]}, expected {self.dim}"
            )

        flat = moved.reshape(-1, self.dim)
        row_bytes = packed_byte_count(self.dim, self.bits)
        payload = bytearray(row_bytes * flat.shape[0])

        cursor = 0
        for row in flat:
            indices = self.quantizer.encode(np.asarray(row))
            packed = pack_indices(indices, self.bits)
            payload[cursor : cursor + row_bytes] = packed
            cursor += row_bytes

        return CompressedArray(
            payload=bytes(payload),
            shape=tuple(values.shape),
            axis=axis,
            bits=self.bits,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
            dtype=str(values.dtype),
            original_bytes=values.nbytes,
            compressed_bytes=len(payload),
            num_vectors=flat.shape[0],
        )

    def decompress(self, compressed: CompressedArray) -> np.ndarray:
        row_bytes = packed_byte_count(compressed.dim, compressed.bits)
        expected_bytes = row_bytes * compressed.num_vectors
        if len(compressed.payload) != expected_bytes:
            raise ValueError("compressed payload has an unexpected length")

        prefix = compressed.shape[:compressed.axis]
        suffix = compressed.shape[compressed.axis + 1 :]
        moved_shape = prefix + suffix + (compressed.dim,)
        quantizer = VectorTurboQuant(
            bits=compressed.bits,
            dim=compressed.dim,
            block_size=compressed.block_size,
            seed=compressed.seed,
        )

        rows = []
        for index in range(compressed.num_vectors):
            start = index * row_bytes
            end = start + row_bytes
            indices = unpack_indices(compressed.payload[start:end], compressed.bits, compressed.dim)
            rows.append(quantizer.decode(indices))

        restored = np.asarray(rows, dtype=np.float32).reshape(moved_shape)
        restored = np.moveaxis(restored, -1, compressed.axis)
        return restored.astype(np.dtype(compressed.dtype), copy=False)

    def compression_ratio(self, array: np.ndarray, axis: int = -1) -> float:
        compressed = self.compress(array, axis=axis)
        return compressed.compression_ratio

    def compress_tensor(self, tensor: np.ndarray) -> CompressedTensor:
        values = np.asarray(tensor)
        flat = values.reshape(-1)
        original_length = int(flat.shape[0])
        pad_length = (-original_length) % self.dim
        if pad_length:
            flat = np.pad(flat, (0, pad_length), mode="constant")
        matrix = flat.reshape(-1, self.dim)
        payload = self.compress(matrix, axis=-1)
        return CompressedTensor(
            payload=payload,
            shape=tuple(values.shape),
            dtype=str(values.dtype),
            original_length=original_length,
            pad_length=pad_length,
        )

    def decompress_tensor(self, compressed: CompressedTensor) -> np.ndarray:
        restored_matrix = self.decompress(compressed.payload)
        flat = restored_matrix.reshape(-1)[: compressed.original_length]
        restored = flat.reshape(compressed.shape)
        return restored.astype(np.dtype(compressed.dtype), copy=False)

    def compress_cache(self, cache: Any, adapter: Optional[Any] = None) -> Any:
        chosen_adapter = adapter or self.cache_adapter
        if chosen_adapter is None:
            from .adapters import NumpyCacheAdapter

            chosen_adapter = NumpyCacheAdapter()
        return chosen_adapter.compress(cache, self)

    def decompress_cache(self, cache: Any, adapter: Optional[Any] = None) -> Any:
        chosen_adapter = adapter or self.cache_adapter
        if chosen_adapter is None:
            from .adapters import NumpyCacheAdapter

            chosen_adapter = NumpyCacheAdapter()
        return chosen_adapter.decompress(cache, self)


TurboQuant = TurboQuantEngine
