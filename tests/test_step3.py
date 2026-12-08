"""Verification tests for Step 3 (efficient LDPC encoder).

Run:  .venv/bin/python -m tests.test_step3
"""

import time

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.code.split_parity_check_matrix import split_parity_check_matrix
from ldpc.encoder.gf2_forward_substitution import gf2_forward_substitution
from ldpc.encoder.gf2_sparse_matmul import gf2_sparse_matmul
from ldpc.encoder.ldpc_encode import ldpc_encode


def test_forward_substitution_by_hand():
    """3 x 3 example worked out by hand.
        T = [1 0 0; 1 1 0; 1 1 1],  v = (1, 1, 0)
        w0 = v0 = 1;  w1 = v1 + w0 = 0;  w2 = v2 + w0 + w1 = 1   ->  w = (1, 0, 1)
    """
    T = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    w = gf2_forward_substitution(T, np.array([1, 1, 0]))
    assert w.tolist() == [1, 0, 1]
    assert (T @ w % 2).tolist() == [1, 1, 0]
    print("PASS  forward substitution by hand: T = [1 0 0; 1 1 0; 1 1 1], v = (1,1,0) -> w = (1,0,1)")


def test_forward_substitution_random():
    """Random lower-triangular T with unit diagonal and 7 right-hand sides at once: T W = V."""
    rng = np.random.default_rng(1)
    m = 50
    T = np.tril(rng.integers(0, 2, (m, m)), k=-1) + np.eye(m, dtype=int)
    V = rng.integers(0, 2, (m, 7))
    W = gf2_forward_substitution(T, V)
    assert np.array_equal(T @ W % 2, V)
    print("PASS  forward substitution: T W = V (mod 2) for a random 50 x 50 T and 7 right-hand sides")


def test_sparse_matmul():
    """Sparse product = ordinary (dense) product mod 2, which serves as the reference."""
    H, _, z = build_parity_check_matrix(576)
    A = split_parity_check_matrix(H, z)[0]
    u = np.random.default_rng(7).integers(0, 2, 288)
    Au = gf2_sparse_matmul(A, u)
    assert Au[0] == (u[47] + u[66] + u[205] + u[236]) % 2          # row 0 by hand
    assert np.array_equal(Au, A.astype(int) @ u % 2)                # one vector
    U = np.random.default_rng(8).integers(0, 2, (288, 50))
    assert np.array_equal(gf2_sparse_matmul(A, U), A.astype(int) @ U % 2)   # 50 vectors at once
    print("PASS  sparse product: (A u)_0 = u47 + u66 + u205 + u236, and A u equals the dense A @ u % 2")


def test_T_inverse_is_running_xor():
    """For our T (identity blocks on the diagonal and just below it), T^-1 v is the
    running XOR of the 24-bit blocks of v:  w_0 = v_0,  w_i = w_(i-1) + v_i."""
    H, _, z = build_parity_check_matrix(576)
    _, _, T, _, _, _ = split_parity_check_matrix(H, z)
    v = np.random.default_rng(2).integers(0, 2, T.shape[0])
    w = gf2_forward_substitution(T, v)
    running_xor = np.cumsum(v.reshape(-1, z), axis=0) % 2      # block i = v_0 + ... + v_i
    assert np.array_equal(w, running_xor.reshape(-1))
    print("PASS  for our T, T^-1 v = running XOR of the 11 blocks of v (w_i = w_(i-1) + v_i)")


def test_phi_is_identity():
    """E T^-1 B + D = I, which is why p1 = (E T^-1 A + C) u needs no extra inverse."""
    H, _, z = build_parity_check_matrix(576)
    A, B, T, C, D, E = split_parity_check_matrix(H, z)
    phi = (E.astype(int) @ gf2_forward_substitution(T, B) + D) % 2
    assert np.array_equal(phi, np.eye(z))
    print("PASS  phi = E T^-1 B + D = I (24 x 24 identity)")


def test_codewords_satisfy_all_checks():
    """1000 random messages: every codeword passes all 288 checks and starts with u."""
    H, _, z = build_parity_check_matrix(576)
    m, n = H.shape
    k = n - m
    U = np.random.default_rng(2026).integers(0, 2, (1000, k))
    X = ldpc_encode(U, H, z)
    assert X.shape == (1000, n) and X.dtype == np.uint8
    syndromes = H.astype(int) @ X.T.astype(int) % 2          # (288, 1000)
    assert not syndromes.any()
    assert np.array_equal(X[:, :k], U)                       # systematic: x = (u, p1, p2)
    print("PASS  1000 random u: H x^T = 0 for every codeword (all 288 checks pass), and x[:288] = u")


def test_check_catches_a_wrong_encoder():
    """Negative control: the H x^T = 0 test must FAIL for a buggy encoder.
    Bug: forget the E T^-1 A term, p1 = C u instead of (E T^-1 A + C) u."""
    H, _, z = build_parity_check_matrix(576)
    A, B, T, C, D, E = (blk.astype(int) for blk in split_parity_check_matrix(H, z))
    u = np.random.default_rng(6).integers(0, 2, 288)
    p1_wrong = C @ u % 2
    p2_wrong = gf2_forward_substitution(T, (A @ u + B @ p1_wrong) % 2)
    x_wrong = np.concatenate([u, p1_wrong, p2_wrong])
    failed = np.flatnonzero(H.astype(int) @ x_wrong % 2)
    assert failed.size > 0 and failed.min() >= 264          # only the bottom z rows (equation (2)) break
    print(f"PASS  negative control: dropping E T^-1 A breaks {failed.size} checks, all in rows 264-287")


def test_single_and_batch_agree():
    H, _, z = build_parity_check_matrix(576)
    U = np.random.default_rng(3).integers(0, 2, (5, 288))
    X = ldpc_encode(U, H, z)
    for i in range(5):
        assert np.array_equal(ldpc_encode(U[i], H, z), X[i])
    print("PASS  encoding one u at a time gives the same codewords as encoding a batch")


def test_linearity():
    """Linear code: encode(0) = 0 and encode(u1 + u2) = encode(u1) + encode(u2) (mod 2)."""
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(4)
    u1, u2 = rng.integers(0, 2, 288), rng.integers(0, 2, 288)
    assert not ldpc_encode(np.zeros(288, dtype=int), H, z).any()
    assert np.array_equal(ldpc_encode((u1 + u2) % 2, H, z),
                          (ldpc_encode(u1, H, z) + ldpc_encode(u2, H, z)) % 2)
    print("PASS  linearity: encode(0) = 0, encode(u1 + u2) = encode(u1) + encode(u2)")


def test_speed():
    H, _, z = build_parity_check_matrix(576)
    U = np.random.default_rng(5).integers(0, 2, (2000, 288))
    start = time.perf_counter()
    ldpc_encode(U, H, z)
    seconds = time.perf_counter() - start
    print(f"INFO  encoding 2000 codewords (576,000 coded bits) took {seconds:.2f} s")


if __name__ == "__main__":
    test_forward_substitution_by_hand()
    test_forward_substitution_random()
    test_sparse_matmul()
    test_T_inverse_is_running_xor()
    test_phi_is_identity()
    test_codewords_satisfy_all_checks()
    test_check_catches_a_wrong_encoder()
    test_single_and_batch_agree()
    test_linearity()
    test_speed()
    print("\nAll Step 3 tests passed.")
