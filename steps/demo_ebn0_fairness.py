"""Demo: why coded and uncoded systems must be compared at the same Eb/N0.

A rate-1/2 repetition code sends every information bit twice, and the receiver
simply adds the two received values. It has no real error-correcting power: all it
does is spend two symbols (twice the energy) on each information bit.

  * Fair comparison   (sigma^2 with Rc = 1/2): the energy per information bit is the
    same as for uncoded BPSK, so the repetition code should be exactly as good as
    uncoded BPSK -- no gain.
  * Unfair comparison (sigma^2 with Rc = 1):   each symbol gets the full energy, so
    each information bit gets twice the energy. The code then looks 3 dB better,
    but only because it was given more energy.

Run:  .venv/bin/python -m steps.demo_ebn0_fairness
"""

import math

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance


def repetition2_ber(sigma2, min_bit_errors, rng, bits_per_batch=100_000):
    """Monte-Carlo BER of the rate-1/2 repetition code at noise variance sigma2."""
    num_bit_errors = 0
    num_bits = 0
    while num_bit_errors < min_bit_errors:
        u = rng.integers(0, 2, size=bits_per_batch)
        x = np.repeat(u, 2)                           # encoder: u0 u0 u1 u1 ... (2 symbols per bit)
        y = awgn_channel(bpsk_modulate(x), sigma2, rng)
        y_combined = y.reshape(-1, 2).sum(axis=1)     # decoder: add the two copies of each bit
        u_hat = hard_decision(y_combined)
        num_bit_errors += np.count_nonzero(u_hat != u)
        num_bits += u.size
    return num_bit_errors / num_bits


def main():
    rng = np.random.default_rng(seed=2026)
    three_db = 10 * math.log10(2)                     # a factor of 2 in energy = 3.01 dB

    print("Rate-1/2 repetition code vs uncoded BPSK (1000 bit errors per simulated point)\n")
    print("Eb/N0    uncoded BPSK   repetition, FAIR     repetition, UNFAIR   uncoded BPSK")
    print("[dB]     (theory)       sigma^2 uses Rc=1/2  sigma^2 uses Rc=1    at Eb/N0 + 3.01 dB")
    for ebn0_db in [0, 2, 4, 6]:
        ber_uncoded = bpsk_ber_theory(ebn0_db)[0]
        ber_fair = repetition2_ber(noise_variance(ebn0_db, code_rate=0.5), 1000, rng)
        ber_unfair = repetition2_ber(noise_variance(ebn0_db, code_rate=1.0), 1000, rng)
        ber_uncoded_plus3db = bpsk_ber_theory(ebn0_db + three_db)[0]
        print(f"{ebn0_db:5d}    {ber_uncoded:.3e}      {ber_fair:.3e}            "
              f"{ber_unfair:.3e}            {ber_uncoded_plus3db:.3e}")

    print("\nFAIR   column = uncoded column           -> repetition gives no gain (correct).")
    print("UNFAIR column = uncoded 3 dB further on  -> a fake 3 dB 'gain' from extra energy.")


if __name__ == "__main__":
    main()
