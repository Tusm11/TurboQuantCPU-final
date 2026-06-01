"""CPU-first TurboQuant convenience API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from .adapters import HuggingFacePastKeyValuesAdapter, NumpyCacheAdapter, TorchStateDictAdapter
from .engine import CompressedArray, TurboQuantEngine


@dataclass(frozen=True)
class CPUCompressionSummary:
    """Summary of a compression round-trip on CPU."""

    original_bytes: int
    compressed_bytes: int
    compression_ratio: float
    bits: int
    dim: int
    block_size: Optional[int]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TurboQuantCPU(TurboQuantEngine):
    """CPU-first wrapper around the core TurboQuant engine."""

    def __init__(
        self,
        bits: int = 2,
        dim: int = 768,
        block_size: Optional[int] = None,
        seed: Optional[int] = 42,
        cache_adapter: Optional[Any] = None,
    ) -> None:
        super().__init__(
            bits=bits,
            dim=dim,
            block_size=block_size,
            seed=seed,
            cache_adapter=cache_adapter or HuggingFacePastKeyValuesAdapter(),
        )

    def summary_for(self, compressed: CompressedArray) -> CPUCompressionSummary:
        return CPUCompressionSummary(
            original_bytes=compressed.original_bytes,
            compressed_bytes=compressed.compressed_bytes,
            compression_ratio=compressed.compression_ratio,
            bits=compressed.bits,
            dim=compressed.dim,
            block_size=compressed.block_size,
        )

    def compress_array(self, array: Any, axis: int = -1) -> CompressedArray:
        return self.compress(array, axis=axis)

    def decompress_array(self, compressed: CompressedArray) -> Any:
        return self.decompress(compressed)

    def compress_state_dict(self, state_dict: Any, adapter: Optional[Any] = None) -> Any:
        chosen_adapter = adapter or TorchStateDictAdapter()
        return self.compress_cache(state_dict, adapter=chosen_adapter)

    def decompress_state_dict(self, state_dict: Any, adapter: Optional[Any] = None) -> Any:
        chosen_adapter = adapter or TorchStateDictAdapter()
        return self.decompress_cache(state_dict, adapter=chosen_adapter)

    def compress_module(self, module: Any) -> Any:
        if not hasattr(module, "state_dict"):
            raise TypeError("module must provide state_dict()")
        return self.compress_state_dict(module.state_dict())

    def load_compressed_state(self, module: Any, compressed_state_dict: Any) -> Any:
        if not hasattr(module, "load_state_dict"):
            raise TypeError("module must provide load_state_dict()")
        restored_state = self.decompress_state_dict(compressed_state_dict)
        module.load_state_dict(restored_state)
        return module


__all__ = ["CPUCompressionSummary", "TurboQuantCPU"]
