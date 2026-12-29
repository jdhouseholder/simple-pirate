import hashlib
import secrets
import struct
from operator import index

import numpy as np

from .gauss_sample import gauss_sample


def random_key():
    return secrets.token_bytes(32)


def rand_mat(rows: int, cols: int, logmod: int) -> np.ndarray:
    rows, cols, logmod = index(rows), index(cols), index(logmod)
    if not (0 <= logmod <= 32):
        raise ValueError("logmod must be between 0 and 32 for uint32 output.")
    n = rows * cols
    buf = secrets.token_bytes(n * 4)
    arr = np.frombuffer(buf, dtype="<u4", count=n)
    if logmod < 32:
        # The bytes backing the view are immutable.
        arr = arr & ((1 << logmod) - 1)
    return arr.reshape(rows, cols)


def shake_rand_rows(
    key: bytes, start: int, stop: int, lwe_secret_dim: int
) -> np.ndarray:
    start, stop, lwe_secret_dim = index(start), index(stop), index(lwe_secret_dim)
    if not 0 <= start <= stop <= 1 << 32:
        raise ValueError("Row range must fit the 32-bit counter")
    out = np.empty((stop - start, lwe_secret_dim), dtype=np.uint32)
    for j in range(stop - start):
        xof = hashlib.shake_256(key + b"\x13\x37" + struct.pack("<I", start + j))
        buf = xof.digest(4 * lwe_secret_dim)
        col = np.frombuffer(buf, dtype="<u4")
        out[j, :] = col
    return out


def shake_rand_mat(key: bytes, rows: int, lwe_secret_dim: int) -> np.ndarray:
    return shake_rand_rows(
        key=key,
        start=0,
        stop=rows,
        lwe_secret_dim=lwe_secret_dim,
    )


def gauss_mat(rows: int, cols: int) -> np.ndarray:
    e = np.empty((rows, cols), dtype=np.int32)
    for i in range(rows):
        for j in range(cols):
            e[i][j] = gauss_sample()
    return e


def _packing_width(basis, delta):
    basis, delta = index(basis), index(delta)
    if min(basis, delta) < 1 or basis * delta > 64:
        raise ValueError("Packed fields must fit in a uint64")
    return basis, delta


def squish(x: np.ndarray, basis: int, delta: int) -> np.ndarray:
    basis, delta = _packing_width(basis, delta)
    rows, cols = x.shape
    if x.dtype.kind not in "biu":
        raise ValueError("Expected an integer matrix")
    if x.size and (x.min() < 0 or int(x.max()) >= 1 << basis):
        raise ValueError("Matrix entry does not fit in the specified bit width")
    squished_cols = (cols + delta - 1) // delta
    squished = np.zeros((rows, squished_cols), dtype=np.uint64)
    for i in range(delta):
        part = x[:, i::delta].astype(np.uint64, copy=False)
        squished[:, : part.shape[1]] |= part << (i * basis)
    return squished


def unsquish(x: np.ndarray, basis: int, delta: int, cols: int) -> np.ndarray:
    basis, delta = _packing_width(basis, delta)
    rows, packed_cols = x.shape
    if not 0 <= cols <= packed_cols * delta:
        raise ValueError("Invalid number of unpacked columns")
    mask = (1 << basis) - 1
    shifts = np.arange(delta, dtype=np.uint64) * basis
    x = x.astype(np.uint64, copy=False)
    unpacked = (x[:, :, np.newaxis] >> shifts[np.newaxis, np.newaxis, :]) & mask
    return unpacked.reshape(rows, packed_cols * delta)[:, :cols]


def expand(x: np.ndarray, mod: int, delta: int) -> np.ndarray:
    mod, delta = index(mod), index(delta)
    if mod < 2 or delta <= 0:
        raise ValueError("mod must be at least 2 and delta must be positive")
    rows, cols = x.shape
    remaining = x.astype(np.uint64)
    digits = np.empty((rows * delta, cols), dtype=np.int64)
    for i in range(delta):
        digits[i::delta] = remaining % mod
        remaining //= mod
    digits -= mod // 2
    return digits


def contract(x: np.ndarray, mod: int, delta: int) -> np.ndarray:
    mod, delta = index(mod), index(delta)
    if mod < 2 or delta <= 0:
        raise ValueError("mod must be at least 2 and delta must be positive")
    rows, cols = x.shape
    if rows % delta != 0:
        raise ValueError("x must be a multiple of delta.")

    original_rows = rows // delta
    digits = (x + (mod // 2)).astype(np.uint64)
    grouped_digits = digits.reshape(original_rows, delta, cols)
    multipliers = mod ** np.arange(delta, dtype=np.uint64)
    reconstructed = np.sum(
        grouped_digits * multipliers[np.newaxis, :, np.newaxis], axis=1
    )
    return reconstructed


def matrix_mul_vec_packed(
    a: np.ndarray, b: np.ndarray, plaintext_modulus: int, basis: int, compression: int
) -> np.ndarray:
    a_unpacked = unsquish(
        a,
        basis=basis,
        delta=compression,
        cols=a.shape[1] * compression,
    )
    output_vec = a_unpacked @ b.astype(np.uint64)
    return output_vec


def round(x, delta, plaintext_modulus):
    v = (x + (delta // 2)) // delta
    return v % plaintext_modulus


def base_p(m, i, p):
    p = index(p)
    for _ in range(i):
        m = m // p
    return m % p


def reconstruct_from_base_p(vals, p):
    # Horner's rule avoids computing the unused power after the top digit,
    # which can overflow even when the original word fits in 64 bits.
    res = np.uint64(0)
    p = np.uint64(p)
    for v in reversed(tuple(vals)):
        res = res * p + np.uint64(v)
    return res


def reconstruct_elem(vals, index, parameters):
    val = reconstruct_from_base_p(vals, parameters.plaintext_modulus)
    if parameters.db_entries_per_zp_element > 0:
        return base_p(
            m=val,
            i=np.uint64(index % parameters.db_entries_per_zp_element),
            p=np.uint64(1 << parameters.bits_per_entry),
        )
    else:
        return val


def chunk(a, n=1):
    return [a[i : i + n] for i in range(0, a.shape[0], n)]
