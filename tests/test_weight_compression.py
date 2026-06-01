"""Tests for weight compression and CompressedModelWrapper."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from turboquant import (
    CompressedModelWrapper,
    WeightCompressor,
    WeightCompressionMetadata,
)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
class TestWeightCompressor:
    """Test WeightCompressor class."""

    def test_compress_single_tensor(self):
        """Test compressing a single tensor."""
        compressor = WeightCompressor(bits=2, dim=768)
        tensor = torch.randn(768, 3072)

        compressed = compressor.compress_tensor(tensor)

        assert compressed.shape == (768, 3072)
        assert compressed.original_bytes > 0
        assert compressed.compressed_bytes > 0
        assert compressed.compression_ratio > 1

    def test_decompress_single_tensor(self):
        """Test decompressing a single tensor."""
        compressor = WeightCompressor(bits=2, dim=768)
        original = torch.randn(768, 3072).float()

        compressed = compressor.compress_tensor(original)
        decompressed = compressor.decompress_tensor(compressed)

        assert decompressed.shape == original.shape
        # Check that decompression is reasonably close
        mse = np.mean((original.numpy() - decompressed) ** 2)
        assert mse < 0.15  # Allow some quantization error (2-bit quantization)

    def test_compress_state_dict(self):
        """Test compressing a model state dict."""
        compressor = WeightCompressor(bits=2, dim=768)

        # Create a simple state dict
        state_dict = {
            "layer1.weight": torch.randn(768, 3072),
            "layer1.bias": torch.randn(768),
            "layer2.weight": torch.randn(3072, 768),
            "layer2.bias": torch.randn(3072),
        }

        compressed_state = compressor.compress_state_dict(state_dict)

        assert len(compressed_state) == len(state_dict)
        # Small biases (768 elements) should not be compressed
        assert torch.is_tensor(compressed_state["layer1.bias"])
        # Large bias (3072 elements) may be compressed
        # Just check that it exists
        assert "layer2.bias" in compressed_state

    def test_decompress_state_dict(self):
        """Test decompressing a model state dict."""
        compressor = WeightCompressor(bits=2, dim=768)

        original_state = {
            "layer1.weight": torch.randn(768, 3072),
            "layer1.bias": torch.randn(768),
        }

        compressed_state = compressor.compress_state_dict(original_state)
        decompressed_state = compressor.decompress_state_dict(compressed_state)

        assert len(decompressed_state) == len(original_state)
        for key in original_state:
            assert key in decompressed_state
            assert decompressed_state[key].shape == original_state[key].shape

    def test_skip_patterns(self):
        """Test skipping tensors by pattern."""
        compressor = WeightCompressor(bits=2, dim=768)

        state_dict = {
            "layer1.weight": torch.randn(768, 3072),
            "layer1.norm.weight": torch.randn(768),
            "layer2.weight": torch.randn(3072, 768),
        }

        compressed_state = compressor.compress_state_dict(
            state_dict, skip_patterns=["norm"]
        )

        # norm.weight should not be compressed
        assert torch.is_tensor(compressed_state["layer1.norm.weight"])

    def test_compression_stats(self):
        """Test getting compression statistics."""
        compressor = WeightCompressor(bits=2, dim=768)

        state_dict = {
            "layer1.weight": torch.randn(768, 3072),
            "layer1.bias": torch.randn(768),
            "layer2.weight": torch.randn(3072, 768),
        }

        stats = compressor.get_compression_stats(state_dict)

        assert "total_original_bytes" in stats
        assert "estimated_compressed_bytes" in stats
        assert "estimated_compression_ratio" in stats
        assert stats["num_tensors"] == 3
        assert stats["num_compressible"] >= 1


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
class TestCompressedModelWrapper:
    """Test CompressedModelWrapper class."""

    @staticmethod
    def create_simple_model():
        """Create a simple test model."""
        return nn.Sequential(
            nn.Linear(768, 3072),
            nn.ReLU(),
            nn.Linear(3072, 768),
        )

    def test_compress_weights(self):
        """Test compressing model weights."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(model, bits=2, dim=768)

        metadata = wrapper.compress_weights()

        assert metadata.bits == 2
        assert metadata.compression_ratio > 1
        assert metadata.num_compressed_tensors > 0
        assert wrapper.compressed_state_dict is not None

    def test_forward_pass_with_compression(self):
        """Test forward pass with compressed weights."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(model, bits=2, dim=768)
        wrapper.compress_weights()

        # Test forward pass
        x = torch.randn(1, 768)
        output = wrapper.forward(x)

        assert output.shape == (1, 768)

    def test_save_and_load_compressed(self):
        """Test saving and loading compressed model."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(model, bits=2, dim=768)
        wrapper.compress_weights()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save
            wrapper.save_compressed(tmpdir)

            # Load
            model2 = self.create_simple_model()
            wrapper2 = CompressedModelWrapper.load_compressed(tmpdir, model2)

            assert wrapper2.compression_metadata is not None
            assert wrapper2.compressed_state_dict is not None

    def test_compression_metadata_save_load(self):
        """Test saving and loading compression metadata."""
        metadata = WeightCompressionMetadata(
            bits=2,
            dim=768,
            block_size=256,
            seed=42,
            original_size_bytes=1000000,
            compressed_size_bytes=100000,
            compression_ratio=10.0,
            num_layers=12,
            num_compressed_tensors=24,
            compression_time_seconds=5.0,
            model_architecture="TestModel",
            dtype="float32",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "metadata.json"
            metadata.save(path)

            loaded = WeightCompressionMetadata.load(path)
            assert loaded.bits == metadata.bits
            assert loaded.compression_ratio == metadata.compression_ratio

    def test_get_compression_stats(self):
        """Test getting compression statistics."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(model, bits=2, dim=768)

        stats = wrapper.get_compression_stats()

        assert "total_original_bytes" in stats
        assert "estimated_compression_ratio" in stats

    def test_skip_patterns_in_wrapper(self):
        """Test skip patterns in wrapper."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(
            model, bits=2, dim=768, skip_patterns=["bias"]
        )
        wrapper.compress_weights()

        # Biases should not be compressed
        for name, value in wrapper.compressed_state_dict.items():
            if "bias" in name:
                assert torch.is_tensor(value)

    def test_different_bit_widths(self):
        """Test compression with different bit widths."""
        model = self.create_simple_model()

        for bits in [1, 2, 3]:
            wrapper = CompressedModelWrapper(model, bits=bits, dim=768)
            metadata = wrapper.compress_weights()

            assert metadata.bits == bits
            assert metadata.compression_ratio > 1

    def test_callable_wrapper(self):
        """Test that wrapper is callable."""
        model = self.create_simple_model()
        wrapper = CompressedModelWrapper(model, bits=2, dim=768)
        wrapper.compress_weights()

        x = torch.randn(1, 768)
        output = wrapper(x)

        assert output.shape == (1, 768)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_weight_compression_integration():
    """Integration test for weight compression workflow."""
    # Create model
    model = nn.Sequential(
        nn.Linear(768, 3072),
        nn.ReLU(),
        nn.Linear(3072, 768),
    )

    # Compress
    wrapper = CompressedModelWrapper(model, bits=2, dim=768)
    metadata = wrapper.compress_weights()

    # Verify compression
    assert metadata.compression_ratio > 1
    print(f"Compression ratio: {metadata.compression_ratio:.2f}x")

    # Test inference
    x = torch.randn(4, 768)
    output = wrapper.forward(x)
    assert output.shape == (4, 768)

    # Save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        wrapper.save_compressed(tmpdir)

        model2 = nn.Sequential(
            nn.Linear(768, 3072),
            nn.ReLU(),
            nn.Linear(3072, 768),
        )
        wrapper2 = CompressedModelWrapper.load_compressed(tmpdir, model2)

        # Test inference on loaded model
        output2 = wrapper2.forward(x)
        assert output2.shape == (4, 768)
