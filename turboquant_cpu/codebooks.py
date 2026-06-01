"""Codebook generation for TurboQuant quantization."""

import numpy as np


def get_codebook(bits: int, dim: int) -> np.ndarray:
    """
    Generate quantization codebook centroids based on paper values.
    
    For each bit-width, we store the optimal scalar quantizer centroids
    that minimize MSE for a standard normal distribution.
    
    Args:
        bits: Number of bits per coordinate (1, 2, or 3)
        dim: Dimension of the vector (not used for scaling in this version)
        
    Returns:
        Array of centroids for the given bit-width
        Shape: (2^bits,) - e.g., [2] for 1-bit, [4] for 2-bit, [8] for 3-bit
    """
    
    if bits == 1:
        # 1-bit quantization: 2 levels (±)
        # Centroid value from paper: sqrt(2/pi)
        centroid_value = np.sqrt(2.0 / np.pi)
        # Return both positive and negative centroids
        codebook = np.array([-centroid_value, centroid_value])
        
    elif bits == 2:
        # 2-bit quantization: 4 levels
        # Centroid values from paper: ±0.453 and ±1.51
        centroid_1 = 0.453
        centroid_2 = 1.51
        # Return all 4 centroids in sorted order
        codebook = np.array([-centroid_2, -centroid_1, centroid_1, centroid_2])
        
    elif bits == 3:
        # 3-bit quantization: 8 levels
        # Centroid values for 3-bit (optimal for Gaussian distribution)
        # Derived from Lloyd's algorithm for 8 levels
        centroids = np.array([
            -1.8627,  # Level 0
            -1.2340,  # Level 1
            -0.6418,  # Level 2
            -0.0943,  # Level 3
             0.0943,  # Level 4
             0.6418,  # Level 5
             1.2340,  # Level 6
             1.8627,  # Level 7
        ])
        codebook = centroids
        
    else:
        raise ValueError(f"Unsupported bit-width: {bits}. Supported: 1, 2, 3 bits.")
    
    return codebook
