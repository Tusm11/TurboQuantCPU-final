"""TurboQuant main class integrating rotation and quantization."""

import numpy as np
from typing import Optional
from turboquant_cpu.rotation import generate_rotation_matrix
from turboquant_cpu.codebooks import get_codebook
from turboquant_cpu.structured_rotation import generate_block_rotations, block_rotate, block_derotate


def quantize(x: np.ndarray, rotation: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """
    Quantize a vector using rotation and nearest centroid assignment.
    
    Args:
        x: Input vector of shape (dim,)
        rotation: Orthogonal rotation matrix of shape (dim, dim)
        codebook: Array of centroid values
        
    Returns:
        Array of centroid indices
    """
    if not isinstance(x, np.ndarray):
        raise TypeError("x must be a numpy array")
    if x.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {x.shape}")
    if rotation.shape[0] != x.shape[0]:
        raise ValueError(f"rotation dimension {rotation.shape[0]} doesn't match x dimension {x.shape[0]}")
    
    y = rotation @ x
    distances = np.abs(y[:, np.newaxis] - codebook[np.newaxis, :])
    indices = np.argmin(distances, axis=1)
    return indices


def dequantize(indices: np.ndarray, rotation: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """
    Reconstruct a vector from quantized indices.
    
    Args:
        indices: Array of centroid indices
        rotation: Orthogonal rotation matrix
        codebook: Array of centroid values
        
    Returns:
        Reconstructed vector
    """
    if not isinstance(indices, np.ndarray):
        raise TypeError("indices must be a numpy array")
    
    y_hat = codebook[indices]
    x_hat = rotation.T @ y_hat
    return x_hat


class TurboQuant:
    """
    Main TurboQuant quantizer class.
    
    Supports both full rotation and blockwise rotation for CPU optimization.
    Supports 1-bit, 2-bit, and 3-bit quantization.
    """
    
    def __init__(
        self,
        bits: int = 2,
        dim: int = 768,
        block_size: int = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize TurboQuant quantizer.
        
        Args:
            bits: Number of bits per coordinate (1, 2, or 3)
            dim: Dimension of vectors to quantize
            block_size: Size of blocks for blockwise rotation
                       If None, use full rotation
                       If int, use blockwise rotation with this block size
                       
        Raises:
            ValueError: If bits not in [1, 2, 3] or dim <= 0
        """
        
        if bits not in [1, 2, 3]:
            raise ValueError(f"bits must be 1, 2, or 3, got {bits}")
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if block_size is not None and block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        
        # Step 1: Store configuration
        self.bits = bits
        self.dim = dim
        self.block_size = block_size
        self.seed = seed
        
        # Step 2: Generate codebook (same for both full and blockwise)
        self.codebook = get_codebook(bits, dim)
        
        # Step 3: Generate rotation(s) based on block_size
        if block_size is None:
            # Full rotation: single large rotation matrix
            self.rotation = generate_rotation_matrix(dim, seed=seed)
            self.rotations = None  # Not used in full rotation mode
        else:
            # Blockwise rotation: list of smaller rotation matrices
            self.rotations = generate_block_rotations(dim, block_size, seed=seed)
            self.rotation = None  # Not used in blockwise mode
    
    def encode(self, x: np.ndarray) -> np.ndarray:
        """
        Quantize a vector to indices.
        
        Args:
            x: Input vector of shape (dim,)
            
        Returns:
            Array of quantization indices of shape (dim,), dtype=int
            
        Raises:
            ValueError: If x has wrong shape or type
        """
        
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be a numpy array")
        if x.ndim != 1:
            raise ValueError(f"x must be 1D, got shape {x.shape}")
        if x.shape[0] != self.dim:
            raise ValueError(f"x dimension {x.shape[0]} doesn't match quantizer dimension {self.dim}")
        
        # Step 1: Apply rotation (full or blockwise)
        if self.block_size is None:
            # Full rotation mode
            y = self.rotation @ x
        else:
            # Blockwise rotation mode
            y = block_rotate(x, self.rotations)
        
        # Step 2: Find nearest centroid for each coordinate
        # Compute distances from all centroids
        distances = np.abs(y[:, np.newaxis] - self.codebook[np.newaxis, :])
        
        # Step 3: Get indices of nearest centroids
        indices = np.argmin(distances, axis=1)
        
        return indices
    
    def decode(self, indices: np.ndarray) -> np.ndarray:
        """
        Reconstruct a vector from quantization indices.
        
        Args:
            indices: Array of quantization indices of shape (dim,), dtype=int
            
        Returns:
            Reconstructed vector of shape (dim,)
            
        Raises:
            ValueError: If indices has wrong shape or type
        """
        
        if not isinstance(indices, np.ndarray):
            raise TypeError("indices must be a numpy array")
        if indices.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {indices.shape}")
        if indices.shape[0] != self.dim:
            raise ValueError(f"indices dimension {indices.shape[0]} doesn't match quantizer dimension {self.dim}")
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError(f"indices must be integer type, got {indices.dtype}")
        
        # Step 1: Map indices to centroid values
        y_hat = self.codebook[indices]
        
        # Step 2: Apply inverse rotation (full or blockwise)
        if self.block_size is None:
            # Full rotation mode: use transpose
            x_hat = self.rotation.T @ y_hat
        else:
            # Blockwise rotation mode: use block derotate
            x_hat = block_derotate(y_hat, self.rotations)
        
        return x_hat
    
    def get_compression_ratio(self) -> float:
        """
        Calculate compression ratio.
        
        Returns:
            Compression ratio (original_bits / compressed_bits)
        """
        original_bits = self.dim * 32  # Assuming float32
        compressed_bits = self.dim * self.bits
        return original_bits / compressed_bits
