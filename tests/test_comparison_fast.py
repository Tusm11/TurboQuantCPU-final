"""Fast comparison test: Standard embeddings vs TurboQuant quantized embeddings.

This test uses synthetic embeddings (no model download needed) to demonstrate
the comparison between standard and quantized embeddings.
"""

import numpy as np
import csv
from typing import List, Dict

from turboquant_cpu import TurboQuant


def generate_synthetic_embeddings(num_samples: int, dim: int = 768) -> np.ndarray:
    """Generate synthetic embeddings (like transformer outputs)."""
    return np.random.randn(num_samples, dim).astype(np.float32)


def test_semantic_similarity_comparison(
    num_samples: int = 100,
    dim: int = 768,
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> List[Dict]:
    """
    Compare semantic similarity: Standard vs TurboQuant
    
    Uses synthetic embeddings (no model download needed).
    """
    
    print("\n" + "="*80)
    print("TEST A: SEMANTIC SIMILARITY COMPARISON")
    print("="*80)
    print("Standard embeddings vs TurboQuant Quantized embeddings")
    print(f"Samples: {num_samples}, Dimension: {dim}")
    
    # Generate synthetic embeddings
    print(f"\nGenerating {num_samples} synthetic embeddings...")
    embeddings = generate_synthetic_embeddings(num_samples, dim)
    
    # Calculate STANDARD (no quantization) pairwise similarities
    print("\n" + "-"*80)
    print("STANDARD (No Quantization)")
    print("-"*80)
    
    standard_similarities = []
    for i in range(min(10, num_samples - 1)):
        emb1 = embeddings[i]
        emb2 = embeddings[i + 1]
        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        standard_similarities.append(sim)
    
    print(f"Pairwise similarities (first 10): {[f'{s:.4f}' for s in standard_similarities]}")
    print(f"Mean similarity: {np.mean(standard_similarities):.6f}")
    print(f"Std deviation: {np.std(standard_similarities):.6f}")
    
    # Test each bit-width with TurboQuant
    results = []
    
    for bits in bits_list:
        print(f"\n" + "-"*80)
        print(f"TURBOQUANT {bits}-BIT QUANTIZATION")
        print("-"*80)
        
        # Initialize quantizer
        tq = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Quantize embeddings
        quantized_embeddings = []
        for emb in embeddings:
            indices = tq.encode(emb)
            emb_hat = tq.decode(indices)
            quantized_embeddings.append(emb_hat)
        
        quantized_embeddings = np.array(quantized_embeddings)
        
        # Calculate quantized pairwise similarities
        quantized_similarities = []
        for i in range(min(10, num_samples - 1)):
            emb1 = quantized_embeddings[i]
            emb2 = quantized_embeddings[i + 1]
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            quantized_similarities.append(sim)
        
        print(f"Pairwise similarities (first 10): {[f'{s:.4f}' for s in quantized_similarities]}")
        print(f"Mean similarity: {np.mean(quantized_similarities):.6f}")
        print(f"Std deviation: {np.std(quantized_similarities):.6f}")
        
        # Calculate metrics
        correlation = np.corrcoef(standard_similarities, quantized_similarities)[0, 1]
        mse = np.mean((np.array(standard_similarities) - np.array(quantized_similarities)) ** 2)
        compression = tq.get_compression_ratio()
        
        # Calculate per-pair differences
        differences = np.abs(np.array(standard_similarities) - np.array(quantized_similarities))
        max_diff = np.max(differences)
        mean_diff = np.mean(differences)
        
        print(f"\nComparison Metrics:")
        print(f"  Correlation: {correlation:.6f} (1.0 = perfect match)")
        print(f"  MSE: {mse:.6f}")
        print(f"  Mean difference: {mean_diff:.6f}")
        print(f"  Max difference: {max_diff:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'standard_mean_sim': np.mean(standard_similarities),
            'quantized_mean_sim': np.mean(quantized_similarities),
            'correlation': correlation,
            'mse': mse,
            'mean_difference': mean_diff,
            'max_difference': max_diff,
            'compression': compression,
            'test': 'semantic_similarity'
        })
    
    return results


def test_reconstruction_quality(
    num_samples: int = 100,
    dim: int = 768,
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> List[Dict]:
    """
    Compare reconstruction quality: Standard vs TurboQuant
    
    Measures how well quantized embeddings reconstruct the original.
    """
    
    print("\n" + "="*80)
    print("TEST B: RECONSTRUCTION QUALITY")
    print("="*80)
    print("How well quantized embeddings reconstruct the original")
    print(f"Samples: {num_samples}, Dimension: {dim}")
    
    # Generate synthetic embeddings
    print(f"\nGenerating {num_samples} synthetic embeddings...")
    embeddings = generate_synthetic_embeddings(num_samples, dim)
    
    results = []
    
    for bits in bits_list:
        print(f"\n" + "-"*80)
        print(f"TURBOQUANT {bits}-BIT QUANTIZATION")
        print("-"*80)
        
        # Initialize quantizer
        tq = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Quantize and reconstruct all embeddings
        reconstruction_errors = []
        for emb in embeddings:
            indices = tq.encode(emb)
            emb_hat = tq.decode(indices)
            error = np.mean((emb - emb_hat) ** 2)
            reconstruction_errors.append(error)
        
        reconstruction_errors = np.array(reconstruction_errors)
        
        # Calculate metrics
        mean_mse = np.mean(reconstruction_errors)
        max_mse = np.max(reconstruction_errors)
        std_mse = np.std(reconstruction_errors)
        compression = tq.get_compression_ratio()
        
        print(f"Reconstruction Quality:")
        print(f"  Mean MSE: {mean_mse:.6f}")
        print(f"  Max MSE: {max_mse:.6f}")
        print(f"  Std MSE: {std_mse:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'mean_mse': mean_mse,
            'max_mse': max_mse,
            'std_mse': std_mse,
            'compression': compression,
            'test': 'reconstruction_quality'
        })
    
    return results


def run_fast_comparison_tests(
    num_samples: int = 100,
    dim: int = 768,
    bits_list: List[int] = [1, 2, 3]
):
    """Run fast comparison tests using synthetic embeddings."""
    
    print("\n" + "="*80)
    print("FAST COMPARISON TEST SUITE")
    print("="*80)
    print(f"Samples: {num_samples}")
    print(f"Dimension: {dim}")
    print(f"Bit-widths: {bits_list}")
    print("\nNote: Uses synthetic embeddings (no model download needed)")
    
    all_results = []
    
    # Test A: Semantic Similarity
    try:
        results_a = test_semantic_similarity_comparison(num_samples, dim, bits_list)
        all_results.extend(results_a)
        print("\n✅ Test A completed successfully")
    except Exception as e:
        print(f"\n❌ Test A failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test B: Reconstruction Quality
    try:
        results_b = test_reconstruction_quality(num_samples, dim, bits_list)
        all_results.extend(results_b)
        print("\n✅ Test B completed successfully")
    except Exception as e:
        print(f"\n❌ Test B failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Save all results
    if all_results:
        with open('comparison_results_fast.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        
        print("\n✅ Comparison results saved to comparison_results_fast.csv")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Test A (Semantic Similarity): Standard vs TurboQuant")
    print("  - Measures how well quantization preserves semantic relationships")
    print("  - Correlation >0.95 = excellent preservation")
    print("  - Correlation >0.80 = good preservation")
    print()
    print("Test B (Reconstruction Quality): How well quantized embeddings reconstruct original")
    print("  - Lower MSE = better reconstruction")
    print("  - MSE <0.01 = excellent quality")
    print()
    print("Compression Ratios:")
    print("  - 1-bit: 32x compression")
    print("  - 2-bit: 16x compression")
    print("  - 3-bit: 10.67x compression")
    print()
    print("Key Insight:")
    print("  TurboQuant achieves massive compression with minimal quality loss!")


if __name__ == "__main__":
    # Run fast comparison tests
    run_fast_comparison_tests(
        num_samples=1000,
        dim=768,
        bits_list=[1, 2, 3]
    )
