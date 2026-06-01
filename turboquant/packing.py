"""Bit-packing helpers for TurboQuant payloads."""

from __future__ import annotations

from math import ceil
from typing import Union

import numpy as np


def packed_byte_count(length: int, bits: int) -> int:
    """Return the number of bytes required to store ``length`` values."""

    if length < 0:
        raise ValueError("length must be non-negative")
    if bits not in (1, 2, 3):
        raise ValueError("bits must be 1, 2, or 3")
    return ceil(length * bits / 8)


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    """Pack small integer indices into a compact byte payload."""

    if bits not in (1, 2, 3):
        raise ValueError("bits must be 1, 2, or 3")

    values = np.asarray(indices, dtype=np.uint8).ravel()
    max_value = (1 << bits) - 1
    if np.any(values > max_value):
        raise ValueError(f"indices exceed the {bits}-bit range")

    buffer = 0
    buffered_bits = 0
    payload = bytearray()

    for value in values:
        buffer |= int(value) << buffered_bits
        buffered_bits += bits
        while buffered_bits >= 8:
            payload.append(buffer & 0xFF)
            buffer >>= 8
            buffered_bits -= 8

    if buffered_bits:
        payload.append(buffer & 0xFF)

    return bytes(payload)


def unpack_indices(
    payload: Union[bytes, bytearray, memoryview],
    bits: int,
    length: int,
) -> np.ndarray:
    """Unpack a compact byte payload back into integer indices."""

    if bits not in (1, 2, 3):
        raise ValueError("bits must be 1, 2, or 3")
    if length < 0:
        raise ValueError("length must be non-negative")

    raw = bytes(payload)
    mask = (1 << bits) - 1
    values = np.empty(length, dtype=np.uint8)

    buffer = 0
    buffered_bits = 0
    offset = 0

    for byte in raw:
        buffer |= byte << buffered_bits
        buffered_bits += 8

        while buffered_bits >= bits and offset < length:
            values[offset] = buffer & mask
            buffer >>= bits
            buffered_bits -= bits
            offset += 1

    if offset != length:
        raise ValueError("payload ended before all indices were unpacked")

    return values


def pack_signs(signs: np.ndarray) -> bytes:
    """Pack a vector of {-1, +1} values into a 1-bit payload."""

    values = np.asarray(signs)
    flat = values.ravel()
    if not np.all(np.isin(flat, (-1, 1))):
        raise ValueError("signs must contain only -1 and +1 values")
    bits = (flat > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little").tobytes()


def unpack_signs(payload: Union[bytes, bytearray, memoryview], length: int) -> np.ndarray:
    """Unpack a 1-bit payload back into a {-1, +1} vector."""

    if length < 0:
        raise ValueError("length must be non-negative")
    raw = np.frombuffer(bytes(payload), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if bits.size < length:
        raise ValueError("payload ended before all signs were unpacked")
    signs = np.where(bits[:length] > 0, 1, -1).astype(np.int8)
    return signs
