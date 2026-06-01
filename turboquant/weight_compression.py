"""Pre-inference weight compression for TurboQuant CPU.

This module handles compressing model weights before inference,
enabling faster loading and reduced memory footprint on CPU systems.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .cpu import TurboQuantCPU
from .engine import CompressedArray, CompressedTensor

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


@dataclass(frozen=True)
class WeightCompressionMetadata:
    """Metadata for compressed model weights."""

    bits: int
    dim: int
    block_size: Optional[int]
    seed: Optional[int]
    original_size_bytes: int
    compressed_size_bytes: int
    compression_ratio: float
    num_layers: int
    num_compressed_tensors: int
    compression_time_seconds: float
    model_architecture: str
    dtype: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        """Save metadata to JSON file."""
        with open(path, "w") as f:
            json.dump(self.as_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> WeightCompressionMetadata:
        """Load metadata from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


class WeightCompressor:
    """Compress model weights for CPU inference."""

    def __init__(
        self,
        bits: int = 2,
        dim: int = 768,
        block_size: Optional[int] = None,
        seed: Optional[int] = 42,
    ) -> None:
        """
        Initialize weight compressor.

        Args:
            bits: Bit-width for quantization (1, 2, or 3)
            dim: Dimension for compression (typically hidden_size)
            block_size: Block size for block-wise rotation (None = full rotation)
            seed: Random seed for reproducibility
        """
        self.bits = bits
        self.dim = dim
        self.block_size = block_size
        self.seed = seed
        self.engine = TurboQuantCPU(
            bits=bits, dim=dim, block_size=block_size, seed=seed
        )

    def compress_tensor(self, tensor: Any) -> CompressedTensor:
        """
        Compress a single tensor (weight or bias).

        Args:
            tensor: PyTorch tensor or NumPy array

        Returns:
            CompressedTensor with compression metadata
        """
        if torch is not None and torch.is_tensor(tensor):
            tensor_np = tensor.detach().cpu().float().numpy()
        else:
            tensor_np = np.asarray(tensor, dtype=np.float32)

        return self.engine.compress_tensor(tensor_np)

    def decompress_tensor(self, compressed: CompressedTensor) -> np.ndarray:
        """
        Decompress a single tensor.

        Args:
            compressed: CompressedTensor to decompress

        Returns:
            NumPy array with original shape and dtype
        """
        return self.engine.decompress_tensor(compressed)

    def compress_state_dict(
        self, state_dict: Dict[str, Any], skip_patterns: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Compress model state dict (weights and biases).

        Args:
            state_dict: PyTorch model state_dict
            skip_patterns: List of patterns to skip (e.g., ['norm', 'bias'])

        Returns:
            Dictionary with compressed tensors
        """
        if skip_patterns is None:
            skip_patterns = []

        compressed_state = {}
        total_original = 0
        total_compressed = 0

        for name, tensor in state_dict.items():
            # Check if we should skip this tensor
            should_skip = any(pattern in name for pattern in skip_patterns)

            if should_skip or not self._is_compressible(tensor):
                # Keep original tensor
                compressed_state[name] = tensor
            else:
                # Compress tensor
                try:
                    compressed = self.compress_tensor(tensor)
                    compressed_state[name] = compressed

                    total_original += compressed.original_bytes
                    total_compressed += compressed.compressed_bytes
                except Exception as e:
                    print(f"Warning: Failed to compress {name}: {e}")
                    compressed_state[name] = tensor

        return compressed_state

    def decompress_state_dict(self, compressed_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decompress model state dict.

        Args:
            compressed_state: Dictionary with compressed tensors

        Returns:
            Dictionary with decompressed tensors
        """
        decompressed_state = {}

        for name, value in compressed_state.items():
            if isinstance(value, CompressedTensor):
                decompressed = self.decompress_tensor(value)
                if torch is not None:
                    decompressed = torch.from_numpy(decompressed)
                decompressed_state[name] = decompressed
            else:
                decompressed_state[name] = value

        return decompressed_state

    def _is_compressible(self, tensor: Any) -> bool:
        """Check if tensor is suitable for compression."""
        if torch is not None and torch.is_tensor(tensor):
            # Skip small tensors (biases, norms)
            if tensor.numel() < 1000:
                return False
            # Only compress float tensors
            return tensor.dtype in [torch.float32, torch.float64, torch.float16]
        else:
            tensor_np = np.asarray(tensor)
            if tensor_np.size < 1000:
                return False
            return tensor_np.dtype in [np.float32, np.float64, np.float16]

    def get_compression_stats(
        self, state_dict: Dict[str, Any], skip_patterns: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Calculate compression statistics without actually compressing.

        Args:
            state_dict: PyTorch model state_dict
            skip_patterns: List of patterns to skip

        Returns:
            Dictionary with compression statistics
        """
        if skip_patterns is None:
            skip_patterns = []

        total_original = 0
        total_compressible = 0
        num_tensors = 0
        num_compressible = 0

        for name, tensor in state_dict.items():
            if torch is not None and torch.is_tensor(tensor):
                size = tensor.numel() * tensor.element_size()
            else:
                tensor_np = np.asarray(tensor)
                size = tensor_np.nbytes

            total_original += size
            num_tensors += 1

            should_skip = any(pattern in name for pattern in skip_patterns)
            if not should_skip and self._is_compressible(tensor):
                total_compressible += size
                num_compressible += 1

        estimated_compressed = total_compressible / (2 ** self.bits)
        estimated_ratio = total_original / (total_original - total_compressible + estimated_compressed)

        return {
            "total_original_bytes": total_original,
            "total_compressible_bytes": total_compressible,
            "estimated_compressed_bytes": estimated_compressed,
            "estimated_compression_ratio": estimated_ratio,
            "num_tensors": num_tensors,
            "num_compressible": num_compressible,
            "bits": self.bits,
            "dim": self.dim,
        }


class CompressedModelWrapper:
    """Wrapper for models with compressed weights and on-the-fly decompression."""

    def __init__(
        self,
        model: Any,
        bits: int = 2,
        dim: int = 768,
        block_size: Optional[int] = None,
        seed: Optional[int] = 42,
        skip_patterns: Optional[list] = None,
    ) -> None:
        """
        Initialize compressed model wrapper.

        Args:
            model: PyTorch model to wrap
            bits: Bit-width for quantization
            dim: Dimension for compression
            block_size: Block size for block-wise rotation
            seed: Random seed
            skip_patterns: Patterns to skip during compression (e.g., ['norm', 'bias'])
        """
        if torch is None:
            raise ImportError("PyTorch is required for CompressedModelWrapper")

        self.model = model
        self.bits = bits
        self.dim = dim
        self.block_size = block_size
        self.seed = seed
        self.skip_patterns = skip_patterns or []

        self.compressor = WeightCompressor(
            bits=bits, dim=dim, block_size=block_size, seed=seed
        )

        # Compression state
        self.compressed_state_dict = None
        self.decompression_cache = {}
        self.compression_metadata = None

    def compress_weights(self) -> WeightCompressionMetadata:
        """
        Compress model weights.

        Returns:
            WeightCompressionMetadata with compression statistics
        """
        print(f"Compressing model weights ({self.bits}-bit)...")
        start_time = time.time()

        # Get original state dict
        original_state = self.model.state_dict()
        original_size = sum(
            v.numel() * v.element_size() if torch.is_tensor(v) else np.asarray(v).nbytes
            for v in original_state.values()
        )

        # Compress state dict
        self.compressed_state_dict = self.compressor.compress_state_dict(
            original_state, skip_patterns=self.skip_patterns
        )

        # Calculate compressed size
        compressed_size = 0
        num_compressed = 0
        for v in self.compressed_state_dict.values():
            if isinstance(v, CompressedTensor):
                compressed_size += v.compressed_bytes
                num_compressed += 1
            elif torch.is_tensor(v):
                compressed_size += v.numel() * v.element_size()

        compression_time = time.time() - start_time
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 0

        self.compression_metadata = WeightCompressionMetadata(
            bits=self.bits,
            dim=self.dim,
            block_size=self.block_size,
            seed=self.seed,
            original_size_bytes=original_size,
            compressed_size_bytes=compressed_size,
            compression_ratio=compression_ratio,
            num_layers=len(original_state),
            num_compressed_tensors=num_compressed,
            compression_time_seconds=compression_time,
            model_architecture=self.model.__class__.__name__,
            dtype=str(next(iter(original_state.values())).dtype),
        )

        print(f"✓ Compression complete in {compression_time:.2f}s")
        print(f"  Original size: {original_size / 1e9:.2f}GB")
        print(f"  Compressed size: {compressed_size / 1e9:.2f}GB")
        print(f"  Compression ratio: {compression_ratio:.2f}x")
        print(f"  Compressed tensors: {num_compressed}/{len(original_state)}")

        return self.compression_metadata

    def save_compressed(self, path: Path | str) -> None:
        """
        Save compressed model to disk.

        Args:
            path: Directory to save compressed model
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if self.compressed_state_dict is None:
            self.compress_weights()

        # Save compressed state dict
        state_path = path / "compressed_state.pkl"
        with open(state_path, "wb") as f:
            pickle.dump(self.compressed_state_dict, f)

        # Save metadata
        metadata_path = path / "compression_metadata.json"
        self.compression_metadata.save(metadata_path)

        # Save model config
        config_path = path / "model_config.json"
        config = {
            "bits": self.bits,
            "dim": self.dim,
            "block_size": self.block_size,
            "seed": self.seed,
            "skip_patterns": self.skip_patterns,
        }
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        print(f"✓ Compressed model saved to {path}")

    @classmethod
    def load_compressed(cls, path: Path | str, model: Any) -> CompressedModelWrapper:
        """
        Load compressed model from disk.

        Args:
            path: Directory containing compressed model
            model: PyTorch model to load weights into

        Returns:
            CompressedModelWrapper with loaded compressed weights
        """
        path = Path(path)

        # Load config
        config_path = path / "model_config.json"
        with open(config_path, "r") as f:
            config = json.load(f)

        # Create wrapper
        wrapper = cls(model, **config)

        # Load compressed state dict
        state_path = path / "compressed_state.pkl"
        with open(state_path, "rb") as f:
            wrapper.compressed_state_dict = pickle.load(f)

        # Load metadata
        metadata_path = path / "compression_metadata.json"
        wrapper.compression_metadata = WeightCompressionMetadata.load(metadata_path)

        print(f"✓ Compressed model loaded from {path}")
        print(f"  Compression ratio: {wrapper.compression_metadata.compression_ratio:.2f}x")

        return wrapper

    def forward(self, *args, **kwargs) -> Any:
        """
        Forward pass with on-the-fly weight decompression.

        This method intercepts the forward pass and decompresses weights
        as needed during computation.
        """
        if self.compressed_state_dict is None:
            # No compression, use original model
            return self.model(*args, **kwargs)

        # Decompress weights into model
        decompressed_state = self.compressor.decompress_state_dict(
            self.compressed_state_dict
        )
        self.model.load_state_dict(decompressed_state)

        # Forward pass
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs) -> Any:
        """
        Generate method for language models.

        Decompresses weights and calls model.generate().
        """
        if self.compressed_state_dict is None:
            return self.model.generate(*args, **kwargs)

        # Decompress weights
        decompressed_state = self.compressor.decompress_state_dict(
            self.compressed_state_dict
        )
        self.model.load_state_dict(decompressed_state)

        # Generate
        return self.model.generate(*args, **kwargs)

    def get_compression_stats(self) -> Dict[str, Any]:
        """Get compression statistics."""
        if self.compression_metadata is None:
            return self.compressor.get_compression_stats(
                self.model.state_dict(), skip_patterns=self.skip_patterns
            )
        return self.compression_metadata.as_dict()

    def __call__(self, *args, **kwargs) -> Any:
        """Make wrapper callable."""
        return self.forward(*args, **kwargs)
