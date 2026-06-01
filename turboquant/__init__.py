"""TurboQuant CPU package."""

from __future__ import annotations

from .adapters import (
    CacheAdapter,
    HuggingFacePastKeyValuesAdapter,
    NumpyCacheAdapter,
    TorchCacheAdapter,
    TorchStateDictAdapter,
)
from .cpu import CPUCompressionSummary, TurboQuantCPU
from .engine import CompressedArray, CompressedTensor, TurboQuant, TurboQuantEngine
from .prod import CompressedProduct, ResidualSketch, TurboQuantProductCPU
from .production_validator import (
    CompressionValidation,
    InferenceMetrics,
    ProductionReport,
    ProductionValidator,
)
from .weight_compression import (
    CompressedModelWrapper,
    WeightCompressor,
    WeightCompressionMetadata,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CacheAdapter",
    "CompressedArray",
    "CompressedTensor",
    "CompressedModelWrapper",
    "CompressionValidation",
    "CPUCompressionSummary",
    "HuggingFacePastKeyValuesAdapter",
    "CompressedProduct",
    "InferenceMetrics",
    "NumpyCacheAdapter",
    "ProductionReport",
    "ProductionValidator",
    "ResidualSketch",
    "TorchCacheAdapter",
    "TorchStateDictAdapter",
    "TurboQuantProductCPU",
    "TurboQuantCPU",
    "TurboQuant",
    "TurboQuantEngine",
    "WeightCompressor",
    "WeightCompressionMetadata",
]
