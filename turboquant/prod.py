"""CPU residual/QJL-style inner-product codec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .engine import CompressedArray
from .packing import pack_signs, unpack_signs
from .cpu import TurboQuantCPU


@dataclass(frozen=True)
class ResidualSketch:
    """1-bit residual sketch used for inner-product correction."""

    payload: bytes
    sketch_dim: int
    residual_scale: float
    original_length: int
    dtype: str

    @property
    def compressed_bytes(self) -> int:
        return len(self.payload)


@dataclass(frozen=True)
class CompressedProduct:
    """Base compression plus a residual sketch."""

    base: CompressedArray
    residual: ResidualSketch
    qjl_dim: int
    dtype: str

    @property
    def original_bytes(self) -> int:
        return self.base.original_bytes

    @property
    def compressed_bytes(self) -> int:
        return self.base.compressed_bytes + self.residual.compressed_bytes


class TurboQuantProductCPU(TurboQuantCPU):
    """TurboQuantCPU with a residual inner-product correction sketch."""

    def _qjl_dim(self, length: int, qjl_dim: Optional[int] = None) -> int:
        if qjl_dim is not None:
            if qjl_dim <= 0:
                raise ValueError("qjl_dim must be positive")
            return qjl_dim
        return length

    def compress_product(self, vector: np.ndarray, qjl_dim: Optional[int] = None) -> CompressedProduct:
        values = np.asarray(vector)
        if values.ndim != 1:
            raise ValueError(f"vector must be 1D, got shape {values.shape}")
        if values.shape[0] != self.dim:
            raise ValueError(f"vector dimension {values.shape[0]} does not match {self.dim}")

        # Use same bits for base as the original engine
        base_bits = self.bits
        base_engine = TurboQuantCPU(
            bits=base_bits,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
        )
        base = base_engine.compress(values)
        base_approx = base_engine.decompress(base)

        residual = values.astype(np.float32, copy=False) - base_approx.astype(np.float32, copy=False)
        sketch_dim = self._qjl_dim(self.dim, qjl_dim=qjl_dim)
        
        # Quantize residual with 2-bit for inner-product correction
        residual_engine = TurboQuantCPU(
            bits=2,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
        )
        residual_compressed = residual_engine.compress(residual)
        payload = residual_compressed.payload
        residual_scale = 1.0  # Already quantized

        return CompressedProduct(
            base=base,
            residual=ResidualSketch(
                payload=payload,
                sketch_dim=sketch_dim,
                residual_scale=residual_scale,
                original_length=self.dim,
                dtype=str(values.dtype),
            ),
            qjl_dim=sketch_dim,
            dtype=str(values.dtype),
        )

    def decompress_product(self, compressed: CompressedProduct) -> np.ndarray:
        base_engine = TurboQuantCPU(
            bits=self.bits,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
        )
        base_approx = base_engine.decompress(compressed.base).astype(np.float32, copy=False)
        
        # Manually decompress the residual using 2-bit quantization
        from .packing import unpack_indices, packed_byte_count
        from turboquant_cpu.quantizer import TurboQuant as VectorTurboQuant
        
        residual_quantizer = VectorTurboQuant(
            bits=2,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
        )
        
        row_bytes = packed_byte_count(self.dim, 2)
        indices = unpack_indices(compressed.residual.payload, 2, self.dim)
        residual_approx = residual_quantizer.decode(indices).astype(np.float32)
        
        restored = base_approx + residual_approx
        return restored.astype(np.dtype(compressed.dtype), copy=False)

    def estimate_inner_product(self, left: np.ndarray, compressed_right: CompressedProduct) -> float:
        restored = self.decompress_product(compressed_right)
        return float(np.dot(np.asarray(left, dtype=np.float32), restored.astype(np.float32)))
