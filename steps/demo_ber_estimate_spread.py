"""Demo: why each BER point needs about 1000 bit errors.

The BER is a probability p (the chance that one bit arrives flipped). A simulation
cannot know p; it estimates it as  p_hat = bit errors / bits sent.

At Eb/N0 = 9 dB the true BER of uncoded BPSK is 3.36e-5. We estimate it 10 times
in two ways and look at how much the estimates scatter:
  (a) a fixed budget of 100,000 bits         -> only about 3.4 errors expected
  (b) keep sending until 1000 errors appear  -> the rule of this project

Relative spread of the estimate is about 1/sqrt(number of errors counted):
  (a) 1/sqrt(3.4) = 55 %,   (b) 1/sqrt(1000) = 3.2 %.

Run:  .venv/bin/python -m steps.demo_ber_estimate_spread
"""

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance
from ldpc.utils.simulate_uncoded_ber import simulate_uncoded_ber


def ber_fixed_bits(ebn0_db, num_bits, rng):
    """BER estimate from a fixed number of bits (no minimum error count)."""
    sigma2 = noise_variance(ebn0_db, code_rate=1.0)
    u = rng.integers(0, 2, size=num_bits)
    u_hat = hard_decision(awgn_channel(bpsk_modulate(u), sigma2, rng))
    num_bit_errors = np.count_nonzero(u_hat != u)
    return num_bit_errors / num_bits, num_bit_errors, num_bits


def run_and_print(title, estimator, ber_true, num_runs=10):
    print(title)
    print("  run   bits sent    errors   BER estimate   estimate / true")
    ratios = []
    for run in range(1, num_runs + 1):
        ber_hat, num_bit_errors, num_bits = estimator()
        ratios.append(ber_hat / ber_true)
        print(f"  {run:3d}  {num_bits:11,d}  {num_bit_errors:7d}   {ber_hat:11.3e}   {ratios[-1]:10.2f}")
    print(f"  -> estimate / true ranges from {min(ratios):.2f} to {max(ratios):.2f}\n")


def main():
    rng = np.random.default_rng(seed=7)
    ebn0_db = 9
    ber_true = bpsk_ber_theory(ebn0_db)[0]
    print(f"Uncoded BPSK at Eb/N0 = {ebn0_db} dB, true BER = {ber_true:.3e}\n")

    run_and_print("(a) fixed budget: 100,000 bits per estimate",
                  lambda: ber_fixed_bits(ebn0_db, 100_000, rng), ber_true)
    run_and_print("(b) project rule: send until at least 1000 bit errors",
                  lambda: simulate_uncoded_ber(ebn0_db, 1000, rng), ber_true)


if __name__ == "__main__":
    main()
