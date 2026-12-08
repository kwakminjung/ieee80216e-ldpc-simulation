"""Verification tests for Step 4 (sum-product decoder).

Run:  .venv/bin/python -m tests.test_step4
"""

import time

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.channel_llr import channel_llr
from ldpc.channel.noise_variance import noise_variance
from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.encoder.ldpc_encode import ldpc_encode
from ldpc.decoder.build_tanner_graph import build_tanner_graph
from ldpc.decoder.check_node_update import check_node_update
from ldpc.decoder.sum_product_decode import sum_product_decode
from ldpc.decoder.sum_product_reference import sum_product_reference
from steps.step4_hamming_walkthrough import H_HAMMING


def test_channel_llr():
    """2y/sigma^2 equals log p(y|bit 0) / p(y|bit 1) computed from the Gaussian pdfs."""
    y, sigma2 = np.array([-1.3, -0.2, 0.0, 0.4, 2.0]), 0.7
    pdf = lambda y, mean: np.exp(-(y - mean) ** 2 / (2 * sigma2))
    assert np.allclose(channel_llr(y, sigma2), np.log(pdf(y, +1) / pdf(y, -1)))
    print("PASS  channel LLR: 2y/sigma^2 = log p(y|0)/p(y|1) from the Gaussian pdfs")


def test_tanner_graph():
    H, _, _ = build_parity_check_matrix(576)
    g = build_tanner_graph(H)
    assert g.num_edges == 1824                                        # one edge per 1 of H
    assert np.array_equal(H[g.edge_check, g.edge_var], np.ones(1824))
    real = g.check_edges < g.num_edges
    assert sorted(set(real.sum(axis=1).tolist())) == [6, 7]           # check degrees
    assert sorted(set((g.var_edges < g.num_edges).sum(axis=1).tolist())) == [2, 3, 6]   # bit degrees
    assert np.all(g.edge_check[g.check_edges[real]] == np.nonzero(real)[0])
    print("PASS  Tanner graph: 1824 edges, check degrees {6, 7}, bit degrees {2, 3, 6}")


def test_check_node_update_formula():
    """Vectorised check update = the slide formula evaluated directly, edge by edge."""
    H = H_HAMMING
    g = build_tanner_graph(H)
    q_vc = np.random.default_rng(3).normal(0, 3, (4, g.num_edges))
    r = check_node_update(q_vc, g)
    for word in range(4):
        for e in range(g.num_edges):
            same_check = np.flatnonzero(g.edge_check == g.edge_check[e])
            P = np.prod(np.tanh(q_vc[word, same_check[same_check != e]] / 2))
            assert np.isclose(r[word, e], np.log((1 + P) / (1 - P)))
    print("PASS  check_node_update = log((1+P)/(1-P)) with P = product of tanh(q/2) of the OTHER edges")


def test_hamming_hand_example():
    q = channel_llr(np.array([-0.9, 1.1, 0.7, -0.3, -1.2, -0.6, 0.9]), 0.5)
    x_hat, iterations = sum_product_decode(q, H_HAMMING)
    assert x_hat.tolist() == [1, 0, 0, 0, 1, 1, 0] and iterations == 1
    print("PASS  Hamming hand example: the wrong bit 3 is corrected in 1 iteration")


def test_matches_reference_on_576():
    """Fast decoder = literal loop decoder on the real code, 0 dB, 3 iterations."""
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(10)
    sigma2 = noise_variance(0.0, 0.5)
    x = ldpc_encode(rng.integers(0, 2, (4, 288)), H, z)
    q = channel_llr(awgn_channel(bpsk_modulate(x), sigma2, rng), sigma2)
    x_fast, iterations = sum_product_decode(q, H, max_iterations=3)
    compared = 0
    for i in range(4):
        if iterations[i] < 3:
            continue                                                  # stopped early, reference runs on
        ref = sum_product_reference(q[i], H, num_iterations=3)[-1]
        assert np.array_equal(x_fast[i], ref["x_hat"])
        compared += 1
    assert compared >= 2
    print(f"PASS  fast decoder = loop decoder on n = 576 ({compared} noisy words at 0 dB, 3 iterations)")


def test_noiseless():
    H, _, z = build_parity_check_matrix(576)
    x = ldpc_encode(np.random.default_rng(11).integers(0, 2, (20, 288)), H, z)
    x_hat, iterations = sum_product_decode(channel_llr(bpsk_modulate(x), 0.5), H)
    assert np.array_equal(x_hat, x) and np.all(iterations == 1)
    print("PASS  noiseless: 20 codewords decoded without error, 1 iteration each")


def test_corrects_flipped_bits():
    """Codeword received cleanly except 10 bits whose LLR points the wrong way."""
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(12)
    x = ldpc_encode(rng.integers(0, 2, (20, 288)), H, z)
    q = channel_llr(bpsk_modulate(x), 1.0)
    for i in range(20):
        wrong = rng.choice(576, 10, replace=False)
        q[i, wrong] *= -0.5                                           # wrong sign, weaker
    assert np.any((q <= 0) != (x == 1), axis=1).all()                 # every word starts with errors
    x_hat, _ = sum_product_decode(q, H)
    assert np.array_equal(x_hat, x)
    print("PASS  10 wrong bits per codeword (20 codewords): all corrected")


def ber_spot_check():
    """Not a pass/fail test: LDPC BER at a few Eb/N0 values, next to uncoded BPSK theory."""
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(2026)
    num_words = 2000
    print(f"\nINFO  spot check, {num_words} codewords ({num_words * 288:,} information bits) per point:")
    for ebn0_db in (1.0, 1.5, 2.0):
        sigma2 = noise_variance(ebn0_db, 0.5)
        u = rng.integers(0, 2, (num_words, 288))
        x = ldpc_encode(u, H, z)
        q = channel_llr(awgn_channel(bpsk_modulate(x), sigma2, rng), sigma2)
        start = time.perf_counter()
        x_hat, iterations = sum_product_decode(q, H)
        seconds = time.perf_counter() - start
        errors = int(np.count_nonzero(x_hat[:, :288] != u))
        print(f"      {ebn0_db:.1f} dB: LDPC BER = {errors / u.size:.2e} ({errors} errors), "
              f"uncoded theory = {bpsk_ber_theory(ebn0_db)[0]:.2e}, "
              f"mean iterations = {iterations.mean():.1f}, decoding {seconds:.1f} s")


if __name__ == "__main__":
    test_channel_llr()
    test_tanner_graph()
    test_check_node_update_formula()
    test_hamming_hand_example()
    test_matches_reference_on_576()
    test_noiseless()
    test_corrects_flipped_bits()
    print("\nAll Step 4 tests passed.")
    ber_spot_check()
