"""Rescale the shift values of the base matrix from z0 = 96 to another expansion factor z."""

import numpy as np


def scale_shift_values(base_matrix, z, z0=96):
    """Equation (129a) of IEEE 802.16e (used for rates 1/2, 2/3 B, 3/4 A/B, 5/6):

        p(f, i, j) = p(i, j)                       if p(i, j) <= 0
                     floor( p(i, j) * z / z0 )     if p(i, j) > 0

    -1 (zero block) and 0 (identity) are kept; positive shifts shrink in
    proportion to z. For n = 576: z = 24, so z / z0 = 1/4 and 94 -> floor(23.5) = 23.

    Parameters
    ----------
    base_matrix : int array (mb x nb)
        Shift values written for z0 (from ieee80216e_base_matrix.py).
    z : int
        Expansion factor of the wanted code length (z = n / 24).
    z0 : int
        Expansion factor the table is written for (96).

    Returns
    -------
    shifts : int array (mb x nb), every entry is -1 or in 0 .. z-1
    """
    shifts = np.array(base_matrix, dtype=int)            # copy, so the table is not modified
    positive = shifts > 0
    shifts[positive] = (shifts[positive] * z) // z0       # // is floor division (exact for integers)
    return shifts
