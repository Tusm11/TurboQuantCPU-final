"""Rotation matrix generation for TurboQuant."""

import numpy as np
from typing import Optional


def generate_rotation_matrix(
    dim: int,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a random orthogonal rotation matrix using QR decomposition.
    
    This function creates a random rotation matrix by:
    1. Sampling a random Gaussian matrix
    2. Applying QR decomposition to orthogonalize it
    3. Ensuring it's a proper rotation (determinant = 1)
    
    Args:
        dim: Dimension of the square matrix (e.g., 768 for embedding size)
        
    Returns:
        An orthogonal matrix of shape (dim, dim) with determinant = 1
    """
    
    if rng is None:
        rng = np.random.default_rng(seed)

    # Step 1: Sample a random Gaussian matrix (mean=0, std=1)
    # This creates a dim x dim matrix with random values from normal distribution
    random_matrix = rng.standard_normal((dim, dim))
    
    # Step 2: Apply QR decomposition
    # Q is orthogonal (Q^T @ Q = I), R is upper triangular
    # We only need Q for our rotation matrix
    Q, R = np.linalg.qr(random_matrix)
    
    # Step 3: Ensure proper rotation (det = 1, not reflection with det = -1)
    # If determinant is negative, flip the sign of first column
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    
    return Q
