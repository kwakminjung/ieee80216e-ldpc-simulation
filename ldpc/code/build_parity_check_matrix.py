"""Build the parity-check matrix H of the IEEE 802.16e rate-1/2 LDPC code."""

from ldpc.code.expand_base_matrix import expand_base_matrix
from ldpc.code.ieee80216e_base_matrix import BASE_MATRIX_RATE_1_2, NB, Z0
from ldpc.code.scale_shift_values import scale_shift_values


def build_parity_check_matrix(n=576):
    """H for code length n (rate 1/2), in three steps:

        1) z = n / 24                              expansion factor (n = 576 -> z = 24)
        2) shifts = floor(p * z / 96) for p > 0    eq. (129a), scale_shift_values()
        3) H = expand every shift into a z x z block

    Parameters
    ----------
    n : int
        Code length; one of the 19 lengths of the standard, 576, 672, ..., 2304.

    Returns
    -------
    H : uint8 array (n/2 x n)    parity-check matrix, m = n/2 rows (checks), n columns (bits)
    shifts : int array (12 x 24) shift values used for this z
    z : int                      expansion factor
    """
    if n not in range(576, 2304 + 1, 96):
        raise ValueError(f"n = {n} is not an IEEE 802.16e LDPC code length (576, 672, ..., 2304)")
    z = n // NB                                               # step 1
    shifts = scale_shift_values(BASE_MATRIX_RATE_1_2, z, Z0)  # step 2
    H = expand_base_matrix(shifts, z)                         # step 3
    return H, shifts, z
