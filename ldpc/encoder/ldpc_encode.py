"""Efficient LDPC encoder (project description slide 12): parity bits straight from H."""

import numpy as np

from ldpc.code.split_parity_check_matrix import split_parity_check_matrix
from ldpc.encoder.gf2_forward_substitution import gf2_forward_substitution
from ldpc.encoder.gf2_sparse_matmul import gf2_sparse_matmul


def ldpc_encode(u, H, z):
    """Systematic codeword x = (u, p1, p2) with H x^T = 0 (mod 2).

    Split H x^T = 0 along H = [A B T; C D E] and x = (u, p1, p2):

        top    m-z rows:   A u + B p1 + T p2 = 0                     (1)
        bottom   z rows:   C u + D p1 + E p2 = 0                     (2)

    (1) gives p2 = T^-1 (A u + B p1). Putting this into (2):

        (E T^-1 B + D) p1 = (E T^-1 A + C) u

    For the 802.16e matrices E T^-1 B + D = I (test_step3.py checks it), so

        p1 = (E T^-1 A + C) u                                        (3)
        p2 = T^-1 (A u + B p1)                                       (4)

    Every "T^-1 (...)" is done by forward substitution; T is never inverted.
    Every product with A, B, C, E uses only the 1s of the (sparse) block.
    All arithmetic is mod 2.

    Parameters
    ----------
    u : (k,) or (N, k) 0/1 array   one message, or N messages (one per row)
    H : (m, n) 0/1 parity-check matrix
    z : int, expansion factor (= length of p1)

    Returns
    -------
    x : (n,) or (N, n) uint8 array, codeword(s) in the same layout as u
    """
    A, B, T, C, D, E = split_parity_check_matrix(H, z)
    u = np.asarray(u, dtype=np.uint8)
    U = u.reshape(-1, u.shape[-1]).T                         # (k, N): one message per column

    Au = gf2_sparse_matmul(A, U)                             # A u, reused in (3) and (4)
    p1 = (gf2_sparse_matmul(E, gf2_forward_substitution(T, Au))
          + gf2_sparse_matmul(C, U)) % 2                     # (3)  E T^-1 (A u) + C u
    p2 = gf2_forward_substitution(T, (Au + gf2_sparse_matmul(B, p1)) % 2)   # (4)

    X = np.vstack([U, p1, p2]).T                             # (N, n): rows are (u, p1, p2)
    return X[0] if u.ndim == 1 else X
