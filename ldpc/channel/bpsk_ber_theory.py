"""Theoretical bit error probability of uncoded BPSK over the AWGN channel."""

import math

import numpy as np


def qfunc(x):
    """Gaussian tail probability  Q(x) = P(Z > x)  for  Z ~ N(0, 1).

    Computed with the complementary error function:  Q(x) = 0.5 * erfc(x / sqrt(2)).
    """
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def bpsk_ber_theory(ebn0_db):
    """Pb = Q( sqrt(2 * Eb/N0) )  for uncoded BPSK with a hard decision at threshold 0.

    Why: if +1 was sent, y = 1 + n, and the decision is wrong when y <= 0, i.e. n <= -1.
         P(n <= -1) = Q(1/sigma). With sigma^2 = 1/(2*Eb/N0) (uncoded, Rc = 1) this is
         Q(sqrt(2*Eb/N0)). By symmetry the same holds when -1 was sent.

    Parameters
    ----------
    ebn0_db : float or array of floats
        Eb/N0 in dB.

    Returns
    -------
    ber : 1-D numpy array, one value per Eb/N0 point
    """
    ebn0_db = np.atleast_1d(np.asarray(ebn0_db, dtype=float))
    ebn0_linear = 10.0 ** (ebn0_db / 10.0)                 # dB -> linear ratio
    return np.array([qfunc(math.sqrt(2.0 * g)) for g in ebn0_linear])
