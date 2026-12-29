from collections.abc import Sequence
from operator import index

import numpy as np


def pad_zeros(data: bytes, multiple: int) -> bytes:
    multiple = index(multiple)
    if multiple <= 0:
        raise ValueError("multiple must be positive")
    pad_len = (-len(data)) % multiple
    if pad_len == 0:
        return data
    return data + b"\x00" * pad_len


def unpad_zeros(padded: bytes, *, require_multiple: int | None = None) -> bytes:
    """Strip all trailing zeros, including any belonging to the original data."""
    if require_multiple is not None:
        require_multiple = index(require_multiple)
        if require_multiple <= 0 or len(padded) % require_multiple:
            raise ValueError(
                "Padded length must be a multiple of a positive block size"
            )
    return padded.rstrip(b"\x00")


def bytes_to_uint64_list(data: bytes, N: int) -> np.ndarray:
    """Pad to a multiple of N bytes and read little-endian 64-bit words."""
    return bytes_to_uint64_list_no_pad(pad_zeros(data, N))


def bytes_to_uint64_list_no_pad(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<u8")


def str_to_uint64_list(s: str, N: int) -> np.ndarray:
    return bytes_to_uint64_list(s.encode("utf8"), N)


def uint64_list_to_bytes(values: Sequence[int]) -> bytes:
    return np.asarray(values, dtype="<u8").tobytes(order="C")


def uint64_list_to_str(values: Sequence[int]) -> str:
    return uint64_list_to_bytes(values).decode("utf8")


def mmap_to_uint64(path):
    return np.memmap(path, dtype="<u8", mode="r")
