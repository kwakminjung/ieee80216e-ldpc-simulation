"""Verification tests for the Step 1 building blocks.

Each test checks one block against a value that can be worked out by hand.

Run:  .venv/bin/python -m tests.test_step1
"""

import math

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory, qfunc
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance


def test_bpsk_mapping():
    """0 -> +1 and 1 -> -1."""
    symbols = bpsk_modulate(np.array([0, 1, 1, 0]))
    assert np.array_equal(symbols, [+1.0, -1.0, -1.0, +1.0])
    print(f"PASS  bpsk_modulate([0 1 1 0]) = {symbols}")


def test_noise_variance():
    """sigma^2 = 1 / (2 * Rc * Eb/N0) at points that are easy to check by hand."""
    assert math.isclose(noise_variance(0.0, 1.0), 0.5)       # Eb/N0 = 1, Rc = 1   -> 1/2
    assert math.isclose(noise_variance(0.0, 0.5), 1.0)       # Eb/N0 = 1, Rc = 1/2 -> 1
    assert math.isclose(noise_variance(10.0, 1.0), 0.05)     # Eb/N0 = 10, Rc = 1  -> 1/20
    print(f"PASS  noise_variance: (0 dB, Rc=1) = {noise_variance(0.0, 1.0)}, "
          f"(0 dB, Rc=1/2) = {noise_variance(0.0, 0.5)}, (10 dB, Rc=1) = {noise_variance(10.0, 1.0)}")


def test_awgn_statistics():
    """The noise that awgn_channel adds has mean 0 and variance sigma^2."""
    rng = np.random.default_rng(seed=1)
    sigma2 = 0.5
    symbols = np.ones(1_000_000)                              # send +1 a million times
    noise = awgn_channel(symbols, sigma2, rng) - symbols
    assert abs(noise.mean()) < 0.005
    assert abs(noise.var() / sigma2 - 1.0) < 0.01
    print(f"PASS  awgn_channel: noise mean = {noise.mean():+.5f} (want 0), "
          f"variance = {noise.var():.5f} (want {sigma2})")


def test_noiseless_loopback():
    """Without noise, hard_decision(bpsk_modulate(u)) gives back u exactly."""
    rng = np.random.default_rng(seed=2)
    u = rng.integers(0, 2, size=100_000)
    u_hat = hard_decision(bpsk_modulate(u))
    num_bit_errors = np.count_nonzero(u_hat != u)
    assert num_bit_errors == 0
    print(f"PASS  noiseless loopback: {num_bit_errors} errors in {u.size} bits")


def test_theory_values():
    """Q(0) = 1/2 and Pb(0 dB) = Q(sqrt(2)) = 0.0786496..."""
    assert math.isclose(qfunc(0.0), 0.5)
    ber_0db = bpsk_ber_theory(0.0)[0]
    assert math.isclose(ber_0db, 0.0786496, rel_tol=1e-6)
    print(f"PASS  theory: Q(0) = {qfunc(0.0)}, Pb(0 dB) = {ber_0db:.7f}")


if __name__ == "__main__":
    test_bpsk_mapping()
    test_noise_variance()
    test_awgn_statistics()
    test_noiseless_loopback()
    test_theory_values()
    print("\nAll Step 1 block tests passed.")
