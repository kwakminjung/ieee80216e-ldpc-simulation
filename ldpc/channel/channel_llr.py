"""Channel LLR of BPSK over AWGN: the decoder's starting information about each bit."""

import numpy as np


def channel_llr(y, sigma2):
    """q_v = log( p(y_v | x_v = 0) / p(y_v | x_v = 1) ) = 2 y_v / sigma^2.

    Derivation (bit 0 -> s = +1, bit 1 -> s = -1, y = s + n, n ~ N(0, sigma^2)):
        p(y | x=0) ~ exp(-(y - 1)^2 / (2 sigma^2)),   p(y | x=1) ~ exp(-(y + 1)^2 / (2 sigma^2))
        log of the ratio = [(y + 1)^2 - (y - 1)^2] / (2 sigma^2) = 4y / (2 sigma^2) = 2y / sigma^2

    Sign  -> which bit is more likely (q > 0: bit 0, q < 0: bit 1).
    Size  -> how sure we are; noisier channel (larger sigma^2) -> smaller |q|.

    Parameters
    ----------
    y : float array, received values
    sigma2 : float, noise variance

    Returns
    -------
    float array, same shape as y
    """
    return 2.0 * np.asarray(y, dtype=float) / sigma2
