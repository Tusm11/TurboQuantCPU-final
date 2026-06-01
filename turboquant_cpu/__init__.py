"""TurboQuant CPU - backward-compatible low-level vector quantization exports."""

__version__ = "0.2.0"

from .codebooks import get_codebook
from .quantizer import TurboQuant, dequantize, quantize
from .rotation import generate_rotation_matrix
from .structured_rotation import block_derotate, block_rotate, generate_block_rotations

__all__ = [
    "__version__",
    "TurboQuant",
    "quantize",
    "dequantize",
    "generate_rotation_matrix",
    "get_codebook",
    "generate_block_rotations",
    "block_rotate",
    "block_derotate",
]
