"""One z-by-z block of H: the identity matrix circularly shifted to the right."""

import numpy as np


def circulant_permutation(shift, z):
    """Return P = identity(z) circularly shifted right by `shift` columns.

    Row r has its single 1 in column (r + shift) mod z. Example, z = 4, shift = 1:

        0 1 0 0
        0 0 1 0
        0 0 0 1
        1 0 0 0      <- the last row wraps around to column 0

    shift = 0 gives the identity matrix. Every row and every column contains
    exactly one 1, so P is a permutation matrix.

    Parameters
    ----------
    shift : int, 0 <= shift < z
    z : int, block size (expansion factor)

    Returns
    -------
    P : uint8 array (z x z)
    """
    identity = np.eye(z, dtype=np.uint8)
    return np.roll(identity, shift, axis=1)      # move every column `shift` places to the right
