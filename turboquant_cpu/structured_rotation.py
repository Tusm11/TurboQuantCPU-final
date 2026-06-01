"""Blockwise rotation optimization for TurboQuant."""

import numpy as np
from typing import Optional
from turboquant_cpu.rotation import generate_rotation_matrix


def generate_block_rotations(
    dim: int,
    block_size: int,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> list:
    """
    Generate independent rotation matrices for each block.
    
    Instead of one large rotation matrix, we split the vector into blocks
    and apply a separate rotation to each block. This is faster on CPU.
    
    Args:
        dim: Total dimension of the vector
        block_size: Size of each block (e.g., 256)
        
    Returns:
        List of rotation matrices, one per block
        Each matrix has shape (block_size, block_size)
    """
    
    if rng is None:
        rng = np.random.default_rng(seed)

    # Step 1: Calculate number of blocks
    # If dim=768 and block_size=256, we get 3 blocks
    num_blocks = dim // block_size
    
    # Step 2: Handle remainder (if dim is not divisible by block_size)
    # If there's a remainder, we need one more block for leftover dimensions
    if dim % block_size != 0:
        num_blocks += 1
    
    # Step 3: Generate a rotation matrix for each block
    rotations = []
    for i in range(num_blocks):
        # Determine actual block size (last block might be smaller)
        current_block_size = block_size
        if i == num_blocks - 1 and dim % block_size != 0:
            # Last block: use remaining dimensions
            current_block_size = dim % block_size
        
        # Generate rotation matrix for this block
        rotation = generate_rotation_matrix(current_block_size, rng=rng)
        rotations.append(rotation)
    
    return rotations


def block_rotate(x: np.ndarray, rotations: list) -> np.ndarray:
    """
    Apply blockwise rotations to a vector.
    
    Split x into blocks and apply corresponding rotation to each block.
    
    Args:
        x: Input vector of shape (dim,)
        rotations: List of rotation matrices from generate_block_rotations()
        
    Returns:
        Rotated vector of shape (dim,)
    """
    
    # Step 1: Initialize output vector
    y = np.zeros_like(x)
    
    # Step 2: Apply rotation to each block
    start_idx = 0
    for rotation in rotations:
        # Get block size from rotation matrix
        block_size = rotation.shape[0]
        end_idx = start_idx + block_size
        
        # Extract block from input vector
        x_block = x[start_idx:end_idx]
        
        # Apply rotation to this block
        y_block = rotation @ x_block
        
        # Store rotated block in output
        y[start_idx:end_idx] = y_block
        
        # Move to next block
        start_idx = end_idx
    
    return y


def block_derotate(y: np.ndarray, rotations: list) -> np.ndarray:
    """
    Apply inverse blockwise rotations to a vector.
    
    This is the inverse of block_rotate. Since rotations are orthogonal,
    the inverse is just the transpose.
    
    Args:
        y: Rotated vector of shape (dim,)
        rotations: List of rotation matrices from generate_block_rotations()
        
    Returns:
        Derotated vector of shape (dim,)
    """
    
    # Step 1: Initialize output vector
    x = np.zeros_like(y)
    
    # Step 2: Apply inverse rotation to each block
    start_idx = 0
    for rotation in rotations:
        # Get block size from rotation matrix
        block_size = rotation.shape[0]
        end_idx = start_idx + block_size
        
        # Extract block from rotated vector
        y_block = y[start_idx:end_idx]
        
        # Apply inverse rotation (transpose for orthogonal matrix)
        x_block = rotation.T @ y_block
        
        # Store derotated block in output
        x[start_idx:end_idx] = x_block
        
        # Move to next block
        start_idx = end_idx
    
    return x
