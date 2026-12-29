import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def matmul_u32_tiled(A, B, Tk=256, Tn=256):
    m, k = A.shape
    if B.shape[0] != k:
        raise ValueError("Matrix dimensions do not match")
    if Tk <= 0 or Tn <= 0:
        raise ValueError("Tile sizes must be positive")
    n = B.shape[1]
    out = np.empty((m, n), dtype=np.uint32)

    for i in prange(m):
        # Reuse tmp buffer across j-tiles
        tmp = np.empty(Tn, dtype=np.uint64)
        for jj in range(0, n, Tn):
            j_max = min(jj + Tn, n)
            seglen = j_max - jj
            # zero only the active segment
            tmp[:seglen] = 0

            for kk in range(0, k, Tk):
                k_max = min(kk + Tk, k)
                for t in range(kk, k_max):
                    a_it = np.uint64(A[i, t])
                    # iterate contiguous slice of B[t, :]
                    b_row = B[t, jj:j_max]
                    for s in range(seglen):
                        tmp[s] += a_it * b_row[s]

            for s in range(seglen):
                out[i, jj + s] = np.uint32(tmp[s])

    return out


@njit(parallel=True, cache=True)
def matvec_packed_fused(a, b, basis, compression):
    rows, squished_cols = a.shape
    if basis <= 0 or compression <= 0 or basis * compression > 64:
        raise ValueError("Packed fields must fit in a uint64")
    if b.shape[0] != squished_cols * compression or b.shape[1] != 1:
        raise ValueError("Expected a column vector matching the padded database width")
    out = np.empty((rows, 1), dtype=np.uint64)
    mask = np.uint64(0xFFFFFFFFFFFFFFFF) >> np.uint64(64 - basis)
    for i in prange(rows):
        acc = np.uint64(0)
        for c in range(squished_cols):
            x = np.uint64(a[i, c])
            base = c * compression
            # extract chunks and accumulate
            for k in range(compression):
                chunk = (x >> np.uint64(k * basis)) & mask
                bk = np.uint64(b[base + k, 0])
                acc += chunk * bk
        out[i, 0] = acc
    return out
