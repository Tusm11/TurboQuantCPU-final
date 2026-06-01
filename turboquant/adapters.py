"""Runtime cache adapters for TurboQuant."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .engine import CompressedArray, CompressedTensor

try:
    import torch
except Exception:  # pragma: no cover - torch is optional
    torch = None


class CacheAdapter(ABC):
    """Adapter interface for nested cache structures."""

    @abstractmethod
    def compress(self, value: Any, engine: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def decompress(self, value: Any, engine: Any) -> Any:
        raise NotImplementedError


class NumpyCacheAdapter(CacheAdapter):
    """Recursively compress and decompress numpy-backed structures."""

    def compress(self, value: Any, engine: Any) -> Any:
        if isinstance(value, np.ndarray):
            return engine.compress(value)
        if isinstance(value, dict):
            return {key: self.compress(item, engine) for key, item in value.items()}
        if isinstance(value, list):
            return [self.compress(item, engine) for item in value]
        if isinstance(value, tuple):
            return tuple(self.compress(item, engine) for item in value)
        return value

    def decompress(self, value: Any, engine: Any) -> Any:
        if isinstance(value, CompressedArray):
            return engine.decompress(value)
        if isinstance(value, dict):
            return {key: self.decompress(item, engine) for key, item in value.items()}
        if isinstance(value, list):
            return [self.decompress(item, engine) for item in value]
        if isinstance(value, tuple):
            return tuple(self.decompress(item, engine) for item in value)
        return value


class TorchCacheAdapter(NumpyCacheAdapter):
    """Recursively compress and decompress torch tensors when torch is available."""

    def compress(self, value: Any, engine: Any) -> Any:
        if torch is not None and torch.is_tensor(value):
            return engine.compress_tensor(value.detach().cpu().numpy())
        return super().compress(value, engine)

    def decompress(self, value: Any, engine: Any) -> Any:
        if isinstance(value, CompressedTensor):
            return engine.decompress_tensor(value)
        restored = super().decompress(value, engine)

        if torch is None:
            return restored

        if isinstance(restored, np.ndarray):
            return torch.from_numpy(restored)
        if isinstance(restored, dict):
            return {key: self.decompress(item, engine) for key, item in restored.items()}
        if isinstance(restored, list):
            return [self.decompress(item, engine) for item in restored]
        if isinstance(restored, tuple):
            return tuple(self.decompress(item, engine) for item in restored)
        return restored


class HuggingFacePastKeyValuesAdapter(TorchCacheAdapter):
    """Adapter for Hugging Face-style past_key_values payloads."""

    def compress(self, value: Any, engine: Any) -> Any:
        if hasattr(value, "to_legacy_cache"):
            value = tuple(value.to_legacy_cache())
        return super().compress(value, engine)

    def decompress(self, value: Any, engine: Any) -> Any:
        return super().decompress(value, engine)


class TorchStateDictAdapter(TorchCacheAdapter):
    """Adapter for model weights, buffers, and tensor dictionaries."""

    pass
