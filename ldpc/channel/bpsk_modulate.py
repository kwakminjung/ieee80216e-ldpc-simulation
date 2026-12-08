"""BPSK modulator (the "BPSK Modulator" block of the system model)."""

import numpy as np


def bpsk_modulate(bits):
    """Map each bit to one BPSK symbol:  0 -> +1,  1 -> -1.

    Formula:  s = 1 - 2*b      (b = 0 gives +1, b = 1 gives -1)

    Every symbol has energy Es = s^2 = 1. The noise-variance formula in
    noise_variance.py relies on this convention.

    Parameters
    ----------
    bits : array of 0/1, any shape
        Coded bits (or the information bits themselves in the uncoded system).

    Returns
    -------
    symbols : float array of the same shape, every entry is +1.0 or -1.0
    """
    bits = np.asarray(bits)
    return 1.0 - 2.0 * bits
