"""Shared evaluation helpers for proof-oriented tests and benchmarks."""

from __future__ import annotations

import ctypes
import gc
import platform
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # torch is optional
    torch = None


def tree_nbytes(value: Any) -> int:
    """Recursively measure the byte footprint of nested cache structures."""

    if value is None:
        return 0

    compressed_bytes = getattr(value, "compressed_bytes", None)
    if isinstance(compressed_bytes, int):
        return compressed_bytes

    if isinstance(value, np.ndarray):
        return int(value.nbytes)

    if torch is not None and torch.is_tensor(value):
        return int(value.nelement() * value.element_size())

    if isinstance(value, dict):
        return sum(tree_nbytes(item) for item in value.values())

    if isinstance(value, (list, tuple)):
        return sum(tree_nbytes(item) for item in value)

    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return sum(tree_nbytes(item) for item in value)
        except TypeError:
            return 0

    return 0


def cache_to_legacy_tuple(cache: Any) -> tuple:
    """Convert a Transformers cache object to tuple form when needed."""

    if isinstance(cache, tuple):
        return cache
    if isinstance(cache, list):
        return tuple(cache)
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    if hasattr(cache, "__iter__"):
        return tuple(cache)
    raise TypeError("Unsupported cache type: {!r}".format(type(cache)))


def rebuild_transformers_cache(cache_tuple: tuple, reference_cache: Any, model: Any) -> Any:
    """Rebuild a Transformers cache object when the runtime expects one."""

    cache_type = type(reference_cache)
    cache_name = cache_type.__name__

    if cache_name == "DynamicCache":
        cache_factory = getattr(cache_type, "from_legacy_cache", None)
        if callable(cache_factory):
            try:
                return cache_factory(cache_tuple)
            except TypeError:
                return cache_factory(cache_tuple, config=model.config)
        return cache_type(ddp_cache_data=cache_tuple, config=model.config)

    if cache_name == "EncoderDecoderCache":
        if len(cache_tuple) != 2:
            raise ValueError("Expected encoder-decoder cache tuple with two parts")
        self_attention = rebuild_transformers_cache(
            cache_tuple[0], reference_cache.self_attention_cache, model
        )
        cross_attention = rebuild_transformers_cache(
            cache_tuple[1], reference_cache.cross_attention_cache, model
        )
        return cache_type(self_attention, cross_attention)

    return cache_tuple


def force_gc() -> None:
    """Run a best-effort garbage collection pass."""

    gc.collect()
    gc.collect()


def current_process_rss_bytes() -> int:
    """Return the current process resident set size in bytes."""

    system_name = platform.system().lower()

    if system_name == "windows":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        success = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not success:
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize)

    try:
        import resource
    except Exception:  # fallback for unknown platforms
        return 0

    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss
    if system_name == "darwin":
        return int(rss)
    return int(rss * 1024)
