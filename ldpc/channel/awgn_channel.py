"""AWGN channel (the adder labelled "AWGN" in the system model)."""

import numpy as np


def awgn_channel(symbols, sigma2, rng):
    """Add white Gaussian noise:  y = s + n,   n ~ N(0, sigma^2), independent per symbol.

    Parameters
    ----------
    symbols : float array
        Transmitted BPSK symbols (+1/-1).
    sigma2 : float
        Noise variance sigma^2 (computed by noise_variance()).
    rng : numpy.random.Generator
        Random number generator. It is passed in (instead of created here) so that
        one fixed seed makes the whole simulation reproducible.

    Returns
    -------
    received : float array with the same shape as `symbols`
    """
    sigma = np.sqrt(sigma2)                                # standard deviation
    noise = sigma * rng.standard_normal(symbols.shape)     # N(0,1) scaled to N(0, sigma^2)
    return symbols + noise
