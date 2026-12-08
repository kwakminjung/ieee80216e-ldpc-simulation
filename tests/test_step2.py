"""Verification tests for Step 2 (parity-check matrix H).

Run:  .venv/bin/python -m tests.test_step2
"""

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.code.circulant_permutation import circulant_permutation
from ldpc.code.ieee80216e_base_matrix import BASE_MATRIX_RATE_1_2
from ldpc.code.scale_shift_values import scale_shift_values
from ldpc.code.split_parity_check_matrix import split_parity_check_matrix


def gf2_rank(matrix):
    """Rank over GF(2) (arithmetic mod 2) by Gaussian elimination with XOR row operations."""
    M = np.array(matrix, dtype=np.uint8) % 2
    num_rows, num_cols = M.shape
    rank = 0
    for col in range(num_cols):
        candidates = np.flatnonzero(M[rank:, col])
        if candidates.size == 0:
            continue                                     # no pivot in this column
        pivot = rank + candidates[0]
        M[[rank, pivot]] = M[[pivot, rank]]              # move pivot row up
        rows_to_clear = np.flatnonzero(M[:, col])
        rows_to_clear = rows_to_clear[rows_to_clear != rank]
        M[rows_to_clear] ^= M[rank]                      # XOR = addition mod 2
        rank += 1
        if rank == num_rows:
            break
    return rank


def test_base_matrix_structure():
    """The typed table has the structure the standard describes (p.626-627)."""
    B = BASE_MATRIX_RATE_1_2
    assert B.shape == (12, 24)
    assert np.all((B == -1) | ((B >= 0) & (B < 96)))
    # Spot checks against the printed table
    assert B[0, 1] == 94 and B[3, 0] == 61 and B[9, 10] == 70 and B[11, 0] == 43 and B[11, 11] == 26
    # Column 12 = h_b: three non-zero entries, top and bottom with equal shift, middle one unpaired
    hb_rows = np.flatnonzero(B[:, 12] >= 0)
    assert hb_rows.tolist() == [0, 5, 11] and B[0, 12] == B[11, 12] == 7 and B[5, 12] == 0
    # Columns 13..23 = H'_b2: dual diagonal of zeros (identity blocks), -1 elsewhere
    expected = -np.ones((12, 11), dtype=int)
    for j in range(11):
        expected[j, j] = 0                               # 1 at row i = j
        expected[j + 1, j] = 0                           # 1 at row i = j + 1
    assert np.array_equal(B[:, 13:], expected)
    print("PASS  base matrix: 12 x 24, h_b = (7 @ row 0, 0 @ row 5, 7 @ row 11), dual diagonal in cols 13-23")


def test_scaling():
    """floor(p * 24 / 96) for p > 0, unchanged for p <= 0."""
    S = scale_shift_values(BASE_MATRIX_RATE_1_2, z=24)
    assert S[0, 1] == 23      # 94 * 24/96 = 23.5  -> 23
    assert S[0, 9] == 20      # 83 * 24/96 = 20.75 -> 20
    assert S[0, 12] == 1      #  7 * 24/96 = 1.75  -> 1
    assert S[7, 6] == 0       #  2 * 24/96 = 0.5   -> 0
    assert S[0, 13] == 0 and S[0, 0] == -1               # 0 and -1 are kept
    assert np.all((S == -1) | ((S >= 0) & (S < 24)))
    assert np.array_equal(S < 0, BASE_MATRIX_RATE_1_2 < 0)   # zero blocks stay zero blocks
    print("PASS  scaling: 94 -> 23, 83 -> 20, 7 -> 1, 2 -> 0, 0 -> 0, -1 -> -1; all shifts in -1..23")


def test_circulant_permutation():
    """Row r has its 1 in column (r + shift) mod z."""
    P = circulant_permutation(1, 4)
    expected = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
    assert np.array_equal(P, expected)
    z = 24
    for shift in range(z):
        P = circulant_permutation(shift, z)
        assert np.all(P.sum(axis=0) == 1) and np.all(P.sum(axis=1) == 1)   # permutation matrix
        assert all(P[r, (r + shift) % z] == 1 for r in range(z))
    assert np.array_equal(circulant_permutation(0, z), np.eye(z))
    print(f"PASS  circulant_permutation: z=4, shift=1 gives\n{expected}\n      and all 24 shifts for z=24 are permutation matrices")


def test_H_size_and_weights():
    H, _, z = build_parity_check_matrix(576)
    assert H.shape == (288, 576) and z == 24
    assert set(np.unique(H).tolist()) == {0, 1}
    assert H.sum() == 76 * 24                            # 76 non-(-1) entries in the base matrix
    row_w, col_w = H.sum(axis=1), H.sum(axis=0)
    assert np.count_nonzero(row_w == 6) == 8 * 24 and np.count_nonzero(row_w == 7) == 4 * 24
    assert np.count_nonzero(col_w == 2) == 11 * 24       # p2 columns (dual diagonal)
    assert np.count_nonzero(col_w == 3) == 8 * 24        # 7 information block columns + h_b
    assert np.count_nonzero(col_w == 6) == 5 * 24        # 5 information block columns
    print(f"PASS  H: {H.shape[0]} x {H.shape[1]}, {H.sum()} ones; "
          f"rows of weight 6/7: {8 * 24}/{4 * 24}; columns of weight 2/3/6: {11 * 24}/{8 * 24}/{5 * 24}")


def test_H_row0_by_hand():
    """Row 0 of H worked out by hand from row 0 of the base matrix.

    Non-zero entries of base row 0 (column j: p -> floor(p/4)) and the bit index j*24 + (0 + shift) % 24:
      j=1: 94->23 -> 47,  j=2: 73->18 -> 66,  j=8: 55->13 -> 205,
      j=9: 83->20 -> 236, j=12: 7->1 -> 289,  j=13: 0->0 -> 312
    """
    H, _, _ = build_parity_check_matrix(576)
    assert np.flatnonzero(H[0]).tolist() == [47, 66, 205, 236, 289, 312]
    print("PASS  row 0 of H: x47 + x66 + x205 + x236 + x289 + x312 = 0 (mod 2), as computed by hand")


def test_full_rank():
    """rank(H) = 288 -> exactly k = 576 - 288 = 288 free information bits (rate exactly 1/2).
    rank of the parity part [B T; D E] = 288 -> for every u there is exactly one parity vector."""
    H, _, _ = build_parity_check_matrix(576)
    rank_H = gf2_rank(H)
    rank_parity = gf2_rank(H[:, 288:])
    assert rank_H == 288 and rank_parity == 288
    print(f"PASS  GF(2) rank: rank(H) = {rank_H}, rank(parity part, 288 x 288) = {rank_parity}")


def test_split():
    H, _, z = build_parity_check_matrix(576)
    A, B, T, C, D, E = split_parity_check_matrix(H, z)
    shapes = [blk.shape for blk in (A, B, T, C, D, E)]
    assert shapes == [(264, 288), (264, 24), (264, 264), (24, 288), (24, 24), (24, 264)]
    assert np.all(np.triu(T, k=1) == 0) and np.all(np.diag(T) == 1)     # lower triangular, 1s on diagonal
    assert np.all(E[:, :-z] == 0) and np.array_equal(E[:, -z:], np.eye(z))  # E = [0 ... 0 I]
    assert np.array_equal(D, circulant_permutation(1, z))                # D: shift 7 -> 1
    print("PASS  split: A 264x288, B 264x24, T 264x264, C 24x288, D 24x24, E 24x264; "
          "T lower triangular with unit diagonal; E = [0 ... 0 I]")


if __name__ == "__main__":
    test_base_matrix_structure()
    test_scaling()
    test_circulant_permutation()
    test_H_size_and_weights()
    test_H_row0_by_hand()
    test_full_rank()
    test_split()
    print("\nAll Step 2 tests passed.")
