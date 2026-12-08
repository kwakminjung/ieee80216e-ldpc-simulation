"""Monte-Carlo BER of uncoded BPSK at one Eb/N0 point (Step 1; reused in Mission 1)."""

import numpy as np

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance


def simulate_uncoded_ber(ebn0_db, min_bit_errors, rng, bits_per_batch=100_000):
    """Monte-Carlo BER of uncoded BPSK at one Eb/N0 point.

    Batches of random bits are sent until at least `min_bit_errors` bit errors
    have been accumulated.

    Returns
    -------
    ber : float            estimated bit error rate = errors / bits
    num_bit_errors : int   bit errors counted
    num_bits : int         information bits sent
    """
    code_rate = 1.0                                   # uncoded: one symbol per information bit
    sigma2 = noise_variance(ebn0_db, code_rate)       # sigma^2 = 1 / (2 * Rc * Eb/N0)

    num_bit_errors = 0
    num_bits = 0
    while num_bit_errors < min_bit_errors:
        u = rng.integers(0, 2, size=bits_per_batch)   # 1) source: random information bits
        x = u                                         # 2) channel encoder (none: uncoded)
        s = bpsk_modulate(x)                          # 3) BPSK: 0 -> +1, 1 -> -1
        y = awgn_channel(s, sigma2, rng)              # 4) AWGN: y = s + n
        u_hat = hard_decision(y)                      # 5) receiver (threshold at 0)
        num_bit_errors += np.count_nonzero(u_hat != u)   # 6) compare with the original bits
        num_bits += u.size

    return num_bit_errors / num_bits, num_bit_errors, num_bits
