"""Expand a matrix of shift values into the full binary parity-check matrix H."""

import numpy as np

from ldpc.code.circulant_permutation import circulant_permutation


def expand_base_matrix(shifts, z):
    """Replace every entry of the (mb x nb) shift matrix by a z-by-z block:

        shift = -1  ->  zero block
        shift >= 0  ->  circulant_permutation(shift, z)

    The result is H of size (mb * z) x (nb * z). Block (i, j) occupies
    rows i*z .. i*z + z-1 and columns j*z .. j*z + z-1.

    Parameters
    ----------
    shifts : int array (mb x nb)
        Shift values already scaled to this z (scale_shift_values.py).
    z : int
        Expansion factor.

    Returns
    -------
    H : uint8 array (mb*z x nb*z) of 0/1
    """
    mb, nb = shifts.shape
    H = np.zeros((mb * z, nb * z), dtype=np.uint8)       # start with all zero blocks
    for i in range(mb):                                  # block row    i -> check rows i*z ...
        for j in range(nb):                              # block column j -> bits       j*z ...
            if shifts[i, j] >= 0:
                H[i * z:(i + 1) * z, j * z:(j + 1) * z] = circulant_permutation(shifts[i, j], z)
    return H
