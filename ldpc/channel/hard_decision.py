"""Hard decision: turn a real-valued (soft) value into a bit."""

import numpy as np


def hard_decision(soft_values):
    """Decide bit 0 if the value is positive, bit 1 otherwise.

    This inverts the BPSK mapping (0 -> +1, 1 -> -1): a positive value is closer
    to +1 (bit 0), a negative value is closer to -1 (bit 1).

    The same rule is used in two places:
      * uncoded receiver: soft value = received symbol y
      * LDPC decoder:     soft value = a-posteriori LLR l_v
                          (l_v > 0 -> bit 0, otherwise bit 1)

    Parameters
    ----------
    soft_values : float array, any shape

    Returns
    -------
    bits : uint8 array of 0/1 with the same shape
    """
    return (np.asarray(soft_values) <= 0).astype(np.uint8)
