"""Step 3 -- encode one message and look at the codeword.

Prints u, p1 and p2 of one codeword, shows that all 288 checks pass, and shows
what one flipped bit does to the checks (link to Step 2 and Step 4).

Run:  .venv/bin/python -m steps.step3_show_encoder
"""

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.encoder.ldpc_encode import ldpc_encode


def bits_to_str(bits):
    return "".join(str(int(b)) for b in bits)


def main():
    H, _, z = build_parity_check_matrix(n=576)
    m, n = H.shape
    k = n - m

    rng = np.random.default_rng(2026)
    u = rng.integers(0, 2, k)
    x = ldpc_encode(u, H, z)
    p1, p2 = x[k:k + z], x[k + z:]

    print(f"Message u: {k} bits -> codeword x = (u, p1, p2): {k} + {z} + {m - z} = {n} bits\n")
    print(f"  u  (first 48 of {k}): {bits_to_str(u[:48])} ...")
    print(f"  p1 (all {z}):          {bits_to_str(p1)}")
    print(f"  p2 (first 48 of {m - z}): {bits_to_str(p2[:48])} ...")
    print(f"  x[:{k}] == u ? {np.array_equal(x[:k], u)}   (systematic code: the message is sent as it is)")

    syndrome = H.astype(int) @ x % 2
    print(f"\nH x^T: {int(syndrome.sum())} of {m} checks fail  -> x is a codeword")
    print(f"Row 0 check: x47 + x66 + x205 + x236 + x289 + x312 = "
          f"{' + '.join(str(x[b]) for b in (47, 66, 205, 236, 289, 312))} = "
          f"{sum(int(x[b]) for b in (47, 66, 205, 236, 289, 312)) % 2} (mod 2)")

    for bit in (66, 400):
        received = x.copy()
        received[bit] ^= 1                                   # noise flips one bit
        failed = np.flatnonzero(H.astype(int) @ received % 2)
        print(f"Flip x{bit}: {failed.size} checks fail, rows {failed.tolist()}  (column weight of bit {bit})")


if __name__ == "__main__":
    main()
