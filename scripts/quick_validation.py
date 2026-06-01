#!/usr/bin/env python
"""Quick validation without loading full model.

This script validates TurboQuant CPU compression on synthetic model-like data
to prove the pipeline works before testing on real models.
"""

import sys
import time
import numpy as np

try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:
    print("Error: torch not installed")
    sys.exit(1)

from turboquant import CompressedModelWrapper, WeightCompressor


def create_qwen_like_model():
    """Create a model similar to Qwen structure."""
    return nn.Sequential(
        nn.Linear(3584, 14336),  # Qwen hidden size to intermediate
        nn.ReLU(),
        nn.Linear(14336, 3584),
        nn.LayerNorm(3584),
        nn.Linear(3584, 14336),
        nn.ReLU(),
        nn.Linear(14336, 3584),
    )


def test_compression():
    """Test weight compression pipeline."""
    print("\n" + "=" * 80)
    print("TURBOQUANT CPU - QUICK VALIDATION")
    print("=" * 80)
    print("Testing compression pipeline on synthetic Qwen-like model\n")

    # Step 1: Create model
    print("Step 1: Creating Qwen-like model...")
    model = create_qwen_like_model()
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Step 2: Compress weights
    print("\nStep 2: Compressing weights (2-bit)...")
    start = time.time()
    wrapper = CompressedModelWrapper(model, bits=2, dim=3584)
    metadata = wrapper.compress_weights()
    compression_time = time.time() - start

    print(f"✓ Compression complete in {compression_time:.2f}s")
    print(f"  Original size: {metadata.original_size_bytes / 1e6:.2f}MB")
    print(f"  Compressed size: {metadata.compressed_size_bytes / 1e6:.2f}MB")
    print(f"  Compression ratio: {metadata.compression_ratio:.2f}x")
    print(f"  Memory reduction: {(1 - metadata.compressed_size_bytes / metadata.original_size_bytes) * 100:.1f}%")

    # Step 3: Test inference
    print("\nStep 3: Testing inference with compressed weights...")
    latencies = []
    for i in range(5):
        x = torch.randn(1, 3584)
        start = time.time()
        with torch.no_grad():
            output = wrapper.forward(x)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        print(f"  Sample {i+1}: {latency:.2f}ms")

    avg_latency = np.mean(latencies)
    print(f"✓ Average latency: {avg_latency:.2f}ms")

    # Step 4: Test quality
    print("\nStep 4: Testing output quality...")
    x_test = torch.randn(1, 3584)

    with torch.no_grad():
        # Original output
        original_output = model(x_test)

        # Compressed output
        compressed_output = wrapper.forward(x_test)

    # Calculate similarity
    similarity = torch.nn.functional.cosine_similarity(
        original_output.flatten().unsqueeze(0),
        compressed_output.flatten().unsqueeze(0),
    ).item()

    mse = torch.mean((original_output - compressed_output) ** 2).item()

    print(f"✓ Quality metrics:")
    print(f"  Output similarity: {similarity:.4f}")
    print(f"  Output MSE: {mse:.6f}")

    # Step 5: Stress test
    print("\nStep 5: Stress testing (10 iterations)...")
    stress_latencies = []
    errors = 0

    for i in range(10):
        try:
            x = torch.randn(1, 3584)
            start = time.time()
            with torch.no_grad():
                _ = wrapper.forward(x)
            latency = (time.time() - start) * 1000
            stress_latencies.append(latency)
        except Exception as e:
            errors += 1
            print(f"  ✗ Iteration {i+1} failed: {e}")

    if stress_latencies:
        print(f"✓ Stress test complete: {len(stress_latencies)}/10 successful")
        print(f"  Avg latency: {np.mean(stress_latencies):.2f}ms")
        print(f"  Std deviation: {np.std(stress_latencies):.2f}ms")
        print(f"  Min/Max: {np.min(stress_latencies):.2f}ms / {np.max(stress_latencies):.2f}ms")

    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    issues = []

    if metadata.compression_ratio < 5:
        issues.append(f"Compression ratio too low: {metadata.compression_ratio:.2f}x (threshold: 5x)")
    else:
        print(f"✅ Compression ratio: {metadata.compression_ratio:.2f}x (threshold: 5x)")

    if avg_latency > 300:
        issues.append(f"Latency too high: {avg_latency:.2f}ms (threshold: 300ms)")
    else:
        print(f"✅ Inference latency: {avg_latency:.2f}ms (threshold: 300ms)")

    if similarity < 0.90:
        issues.append(f"Quality too low: {similarity:.4f} (threshold: 0.90)")
    else:
        print(f"✅ Output similarity: {similarity:.4f} (threshold: 0.90)")

    if mse > 0.01:
        issues.append(f"MSE too high: {mse:.6f} (threshold: 0.01)")
    else:
        print(f"✅ Output MSE: {mse:.6f} (threshold: 0.01)")

    if errors > 0:
        issues.append(f"Stress test failures: {errors}/10")
    else:
        print(f"✅ Stress test: 10/10 successful")

    print()

    if issues:
        print("⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        status = "FAIL"
    else:
        print("✅ ALL CHECKS PASSED")
        status = "PASS"

    print("=" * 80)
    print(f"Status: {status}")
    print("=" * 80 + "\n")

    return status == "PASS"


if __name__ == "__main__":
    success = test_compression()
    sys.exit(0 if success else 1)
