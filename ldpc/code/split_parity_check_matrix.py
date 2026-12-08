"""Cut H into the six sub-matrices used by the efficient encoder."""


def split_parity_check_matrix(H, z):
    """Partition H (slide 9 of the project description):

                  k cols    z cols    m-z cols
        H  =  [     A         B          T     ]   m-z rows
              [     C         D          E     ]   z rows

    Columns:  0 .. k-1      -> information bits u
              k .. k+z-1    -> first parity part p1 (z bits)
              k+z .. n-1    -> second parity part p2 (m-z bits)

    For n = 576, z = 24, k = m = 288:
        A 264x288, B 264x24, T 264x264, C 24x288, D 24x24, E 24x264.

    Parameters
    ----------
    H : array (m x n)
    z : int, expansion factor

    Returns
    -------
    A, B, T, C, D, E : array views into H (no copies)
    """
    m, n = H.shape
    k = n - m
    top, bottom = H[:m - z, :], H[m - z:, :]              # first m-z rows / last z rows
    A, B, T = top[:, :k], top[:, k:k + z], top[:, k + z:]
    C, D, E = bottom[:, :k], bottom[:, k:k + z], bottom[:, k + z:]
    return A, B, T, C, D, E
