"""Validation tests for TurboQuant quantization."""

import numpy as np
from turboquant_cpu.rotation import generate_rotation_matrix
from turboquant_cpu.codebooks import get_codebook
from turboquant_cpu.quantizer import TurboQuant


def test_distortion_1bit():
    """
    Test 1-bit quantization distortion.
    
    Generate random vectors and measure MSE.
    Expected MSE ≈ 0.36
    """
    
    # Configuration
    dim = 768
    bits = 1
    num_samples = 1000
    
    # Step 1: Generate rotation matrix and codebook
    rotation = generate_rotation_matrix(dim)
    codebook = get_codebook(bits, dim)
    
    # Step 2: Generate random vectors from standard normal distribution
    # Shape: (num_samples, dim)
    vectors = np.random.randn(num_samples, dim)
    
    # Step 3: Quantize and dequantize each vector
    mse_values = []
    for x in vectors:
        # Quantize: get indices
        indices = np.argmin(np.abs(rotation @ x)[:, np.newaxis] - codebook[np.newaxis, :], axis=1)
        # Dequantize: reconstruct vector
        y_hat = codebook[indices]
        x_hat = rotation.T @ y_hat
        # Compute MSE for this sample
        mse = np.mean((x - x_hat) ** 2)
        mse_values.append(mse)
    
    # Step 4: Compute average MSE across all samples
    avg_mse = np.mean(mse_values)
    
    # Step 5: Print results and check if close to target
    print(f"1-bit MSE: {avg_mse:.4f} (target: 0.36)")
    assert 0.30 < avg_mse < 0.42, f"1-bit MSE {avg_mse} out of expected range"


def test_distortion_2bit():
    """
    Test 2-bit quantization distortion.
    
    Generate random vectors and measure MSE.
    Expected MSE ≈ 0.117
    """
    
    # Configuration
    dim = 768
    bits = 2
    num_samples = 1000
    
    # Step 1: Generate rotation matrix and codebook
    rotation = generate_rotation_matrix(dim)
    codebook = get_codebook(bits, dim)
    
    # Step 2: Generate random vectors from standard normal distribution
    # Shape: (num_samples, dim)
    vectors = np.random.randn(num_samples, dim)
    
    # Step 3: Quantize and dequantize each vector
    mse_values = []
    for x in vectors:
        # Quantize: get indices
        indices = np.argmin(np.abs(rotation @ x)[:, np.newaxis] - codebook[np.newaxis, :], axis=1)
        # Dequantize: reconstruct vector
        y_hat = codebook[indices]
        x_hat = rotation.T @ y_hat
        # Compute MSE for this sample
        mse = np.mean((x - x_hat) ** 2)
        mse_values.append(mse)
    
    # Step 4: Compute average MSE across all samples
    avg_mse = np.mean(mse_values)
    
    # Step 5: Print results and check if close to target
    print(f"2-bit MSE: {avg_mse:.4f} (target: 0.117)")
    assert 0.10 < avg_mse < 0.13, f"2-bit MSE {avg_mse} out of expected range"


def test_turboquant_class():
    """
    Test TurboQuant class with both full and blockwise rotation.
    """
    
    dim = 768
    bits = 2
    x = np.random.randn(dim)
    
    # Test full rotation
    tq_full = TurboQuant(bits=bits, dim=dim, block_size=None)
    codes_full = tq_full.encode(x)
    x_hat_full = tq_full.decode(codes_full)
    mse_full = np.mean((x - x_hat_full) ** 2)
    print(f"Full rotation MSE: {mse_full:.6f}")
    assert mse_full > 0, "MSE should be positive"
    
    # Test blockwise rotation
    tq_block = TurboQuant(bits=bits, dim=dim, block_size=256)
    codes_block = tq_block.encode(x)
    x_hat_block = tq_block.decode(codes_block)
    mse_block = np.mean((x - x_hat_block) ** 2)
    print(f"Blockwise rotation MSE: {mse_block:.6f}")
    assert mse_block > 0, "MSE should be positive"


if __name__ == "__main__":
    print("Running distortion validation tests...\n")
    test_distortion_1bit()
    print()
    test_distortion_2bit()
    print()
    test_turboquant_class()
    print("\nAll tests passed!")
