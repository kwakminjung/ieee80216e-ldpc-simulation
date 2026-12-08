"""Multiply a sparse 0/1 matrix by 0/1 vectors over GF(2), using only the positions of its 1s."""

import numpy as np


def gf2_sparse_matmul(M, V):
    """Return M V (mod 2), row by row from the 1s of M.

    Row i of M V is  sum_j M[i,j] V[j] (mod 2) = XOR of the V[j] at the columns j
    where row i of M has a 1 -- the same way a parity check is read in Step 2.
    Example: row 0 of A has its 1s at columns 47, 66, 205, 236, so
        (A u)_0 = u47 + u66 + u205 + u236   (mod 2).
    The zeros of M (98.5 % of A) are skipped: no multiplications by 0.

    Parameters
    ----------
    M : (r, c) 0/1 array with few 1s
    V : (c,) or (c, N) 0/1 array; N columns = N vectors multiplied at once

    Returns
    -------
    (r,) or (r, N) uint8 array
    """
    M = np.asarray(M)
    V = np.asarray(V, dtype=np.int64)
    result = np.zeros((M.shape[0],) + V.shape[1:], dtype=np.int64)
    for i in range(M.shape[0]):
        ones = np.flatnonzero(M[i])                  # columns where row i of M has a 1
        if ones.size:
            result[i] = V[ones].sum(axis=0) % 2      # XOR of those entries of V
    return result.astype(np.uint8)
