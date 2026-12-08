"""Step 4a -- one iteration of sum-product decoding by hand, on the (7,4) Hamming code.

Every number printed here can be checked with a calculator: tanh, product, log.
At the end the fast decoder (sum_product_decode) must give the same result.

Run:  .venv/bin/python -m steps.step4_hamming_walkthrough
"""

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.channel_llr import channel_llr
from ldpc.channel.hard_decision import hard_decision
from ldpc.decoder.sum_product_decode import sum_product_decode
from ldpc.decoder.sum_product_reference import sum_product_reference

H_HAMMING = np.array([[1, 1, 0, 1, 1, 0, 0],      # check 0: x0 + x1 + x3 + x4 = 0
                      [1, 0, 1, 1, 0, 1, 0],      # check 1: x0 + x2 + x3 + x5 = 0
                      [0, 1, 1, 1, 0, 0, 1]])     # check 2: x1 + x2 + x3 + x6 = 0


def fmt(values):
    return "[" + ", ".join(f"{v:+.2f}" for v in values) + "]"


def main():
    H = H_HAMMING
    x = np.array([1, 0, 0, 0, 1, 1, 0])                 # a codeword: H x^T = 0
    y = np.array([-0.9, 1.1, 0.7, -0.3, -1.2, -0.6, 0.9])   # received; bit 3 sent as +1, came out -0.3
    sigma2 = 0.5
    q = channel_llr(y, sigma2)

    print("Sent codeword x       :", x.tolist(), "  BPSK s =", fmt(1 - 2 * x))
    print("Received y            :", fmt(y), f"  (sigma^2 = {sigma2})")
    print("Channel LLR q = 2y/s^2:", fmt(q))
    hard = hard_decision(q)
    print("Hard decision of q    :", hard.tolist(), " <- bit 3 is wrong;",
          "failed checks:", np.flatnonzero(H @ hard % 2).tolist())

    print("\nIteration 1, step 2 -- check 0 (bits 0, 1, 3, 4) answers bit 3:")
    others = [0, 1, 4]
    t = np.tanh(q[others] / 2)
    P = np.prod(t)
    print(f"  tanh(q/2) of the others 0, 1, 4: {fmt(t)}")
    print(f"  P = product = {P:+.3f}   ->   r(c0->v3) = log((1+P)/(1-P)) = {np.log((1 + P) / (1 - P)):+.3f}")
    print("  signs of the others: (-)(+)(-) = (+) -> 'for an even check, bit 3 should be 0'")

    step = sum_product_reference(q, H, num_iterations=1)[0]
    print("\nAll check-to-bit messages r(c->v) of iteration 1:")
    for c in range(H.shape[0]):
        line = "  ".join(f"v{v}: {step['r'][(c, v)]:+.3f}" for v in np.flatnonzero(H[c]))
        print(f"  check {c} -> {line}")

    print("\nStep 4 -- APP  l_v = q_v + sum of the r arriving at v:")
    for v in range(H.shape[1]):
        incoming = [step["r"][(c, v)] for c in np.flatnonzero(H[:, v])]
        print(f"  l_{v} = {q[v]:+.2f} " + " ".join(f"{r:+.3f}" for r in incoming)
              + f" = {step['app'][v]:+.3f}  -> bit {step['x_hat'][v]}")
    print("Step 5 -- decision x_hat:", step["x_hat"].tolist(),
          "  Step 6 -- H x_hat^T =", step["syndrome"].tolist(), "-> all checks pass, stop")
    print("x_hat == x ?", np.array_equal(step["x_hat"], x))

    x_fast, iterations = sum_product_decode(q, H, max_iterations=50)
    print(f"\nFast decoder: x_hat = {x_fast.tolist()}, stopped after {iterations} iteration(s)")


if __name__ == "__main__":
    main()
