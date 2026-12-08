"""Solve T w = v over GF(2) when T is lower triangular with 1s on its diagonal."""

import numpy as np


def gf2_forward_substitution(T, v):
    """Return w with T w = v (mod 2), solving from the top row down.

    Row i of T w = v reads (mod 2)

        T[i,0] w[0] + ... + T[i,i-1] w[i-1] + 1 * w[i] = v[i]

    because T[i,i] = 1 and T[i,j] = 0 for j > i (lower triangular). When we reach
    row i, w[0..i-1] are already known, so

        w[i] = v[i] + sum of w[j] over the j < i with T[i,j] = 1     (mod 2)

    (in GF(2), minus = plus). This computes T^-1 v without ever forming T^-1.

    Parameters
    ----------
    T : (m, m) 0/1 array, lower triangular with unit diagonal
    v : (m,) or (m, N) 0/1 array; N columns = N right-hand sides solved at once

    Returns
    -------
    w : uint8 array, same shape as v
    """
    T = np.asarray(T)
    w = np.array(v, dtype=np.int64)          # copy; w[i] starts as v[i] and is then corrected
    for i in range(1, T.shape[0]):           # row 0: w[0] = v[0], nothing to add
        known = np.flatnonzero(T[i, :i])     # the already-solved w[j] that appear in row i
        if known.size:
            w[i] = (w[i] + w[known].sum(axis=0)) % 2
    return w.astype(np.uint8)
