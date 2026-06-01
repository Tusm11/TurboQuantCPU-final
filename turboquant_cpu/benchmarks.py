"""Benchmarking suite for TurboQuant CPU performance."""

import numpy as np
import time
import matplotlib.pyplot as plt
from turboquant_cpu.quantizer import TurboQuant


def benchmark_runtime():
    """
    Benchmark quantization and dequantization runtime.
    
    Compare full rotation vs blockwise rotation across different dimensions.
    """
    
    # Step 1: Configuration
    dimensions = [128, 384, 768, 1536, 3072]
    bits = 2
    block_size = 256
    num_iterations = 100  # Number of times to run each operation
    
    # Step 2: Print header
    print("=" * 80)
    print("TurboQuant Runtime Benchmark")
    print("=" * 80)
    print(f"Bits: {bits}, Block Size: {block_size}, Iterations: {num_iterations}\n")
    
    # Step 3: Benchmark each dimension
    for dim in dimensions:
        print(f"Dimension: {dim}")
        print("-" * 80)
        
        # Generate random test vector
        x = np.random.randn(dim)
        
        # Initialize quantizers
        tq_full = TurboQuant(bits=bits, dim=dim, block_size=None)
        tq_block = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Benchmark Full Rotation - Encode
        start_time = time.time()
        for _ in range(num_iterations):
            indices = tq_full.encode(x)
        full_encode_time = (time.time() - start_time) / num_iterations * 1000  # Convert to ms
        
        # Benchmark Full Rotation - Decode
        start_time = time.time()
        for _ in range(num_iterations):
            x_hat = tq_full.decode(indices)
        full_decode_time = (time.time() - start_time) / num_iterations * 1000  # Convert to ms
        
        # Benchmark Blockwise Rotation - Encode
        start_time = time.time()
        for _ in range(num_iterations):
            indices = tq_block.encode(x)
        block_encode_time = (time.time() - start_time) / num_iterations * 1000  # Convert to ms
        
        # Benchmark Blockwise Rotation - Decode
        start_time = time.time()
        for _ in range(num_iterations):
            x_hat = tq_block.decode(indices)
        block_decode_time = (time.time() - start_time) / num_iterations * 1000  # Convert to ms
        
        # Step 4: Print results for this dimension
        print(f"Full Rotation:")
        print(f"  Encode:  {full_encode_time:.4f} ms")
        print(f"  Decode:  {full_decode_time:.4f} ms")
        print(f"  Total:   {full_encode_time + full_decode_time:.4f} ms")
        print()
        print(f"Blockwise Rotation (block_size={block_size}):")
        print(f"  Encode:  {block_encode_time:.4f} ms")
        print(f"  Decode:  {block_decode_time:.4f} ms")
        print(f"  Total:   {block_encode_time + block_decode_time:.4f} ms")
        print()
        
        # Step 5: Calculate speedup
        speedup_encode = full_encode_time / block_encode_time
        speedup_decode = full_decode_time / block_decode_time
        print(f"Speedup (Blockwise vs Full):")
        print(f"  Encode:  {speedup_encode:.2f}x")
        print(f"  Decode:  {speedup_decode:.2f}x")
        print()


def benchmark_distortion_tradeoff():
    """
    Benchmark distortion (MSE) across different block sizes.
    
    Show the tradeoff: smaller blocks are faster but have higher distortion.
    """
    
    # Step 1: Configuration
    dim = 768
    bits = 2
    num_samples = 500  # Number of random vectors to test
    block_sizes = [None, 64, 128, 256, 384, 768]  # None = full rotation
    
    # Step 2: Initialize storage for results
    mse_results = []
    block_size_labels = []
    
    # Step 3: Test each block size
    print("=" * 80)
    print("Distortion vs Block Size Tradeoff")
    print("=" * 80)
    print(f"Dimension: {dim}, Bits: {bits}, Samples: {num_samples}\n")
    
    for block_size in block_sizes:
        # Initialize quantizer with this block size
        tq = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Generate random test vectors
        vectors = np.random.randn(num_samples, dim)
        
        # Step 4: Compute MSE for each vector
        mse_values = []
        for x in vectors:
            # Encode and decode
            indices = tq.encode(x)
            x_hat = tq.decode(indices)
            
            # Compute MSE
            mse = np.mean((x - x_hat) ** 2)
            mse_values.append(mse)
        
        # Step 5: Compute average MSE
        avg_mse = np.mean(mse_values)
        mse_results.append(avg_mse)
        
        # Create label for this block size
        if block_size is None:
            label = "Full"
            block_size_labels.append(label)
        else:
            label = f"{block_size}"
            block_size_labels.append(label)
        
        # Print result
        print(f"Block Size: {label:>6} | MSE: {avg_mse:.6f}")
    
    print()
    
    # Step 6: Create plot
    # X-axis: block sizes (convert None to "Full" for plotting)
    x_labels = block_size_labels
    x_positions = np.arange(len(x_labels))
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Plot MSE vs block size
    plt.plot(x_positions, mse_results, marker='o', linewidth=2, markersize=8, color='blue')
    
    # Step 7: Customize plot
    plt.xlabel('Block Size', fontsize=12)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=12)
    plt.title(f'Distortion vs Block Size (dim={dim}, bits={bits})', fontsize=14)
    plt.xticks(x_positions, x_labels)
    plt.grid(True, alpha=0.3)
    
    # Add value labels on points
    for i, mse in enumerate(mse_results):
        plt.text(i, mse + 0.0001, f'{mse:.5f}', ha='center', va='bottom', fontsize=9)
    
    # Step 8: Save and show plot
    plt.tight_layout()
    plt.savefig('distortion_vs_blocksize.png', dpi=150)
    print("Plot saved as 'distortion_vs_blocksize.png'")
    plt.show()


if __name__ == "__main__":
    print("Choose benchmark to run:")
    print("1. Runtime benchmark")
    print("2. Distortion tradeoff")
    choice = input("Enter choice (1 or 2): ")
    
    if choice == "1":
        benchmark_runtime()
    elif choice == "2":
        benchmark_distortion_tradeoff()
    else:
        print("Invalid choice")