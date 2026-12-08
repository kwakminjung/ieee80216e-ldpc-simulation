"""Slow, literal sum-product decoder: plain loops that follow slide 13-14 symbol by symbol.

Used for the hand example (step4_hamming_walkthrough.py) and as an independent
reference that the fast decoder must agree with (test_step4.py).
"""

import numpy as np

from ldpc.decoder.check_node_update import TANH_PRODUCT_LIMIT


def sum_product_reference(channel_llr, H, num_iterations):
    """Run exactly num_iterations iterations (no early stop) and record every message.

    Returns a list with one dict per iteration:
        r      {(c, v): r_{c->v}}
        q      {(v, c): q_{v->c}}  after the variable update of that iteration
        app    (n,) array l_v
        x_hat  (n,) hard decisions
        syndrome (m,) H x_hat^T mod 2
    """
    H = np.asarray(H)
    m, n = H.shape
    V = [np.flatnonzero(H[c]).tolist() for c in range(m)]       # V(c): bits in check c
    C = [np.flatnonzero(H[:, v]).tolist() for v in range(n)]    # C(v): checks containing bit v

    q = {(v, c): float(channel_llr[v]) for v in range(n) for c in C[v]}     # step 1
    history = []
    for _ in range(num_iterations):
        r = {}
        for c in range(m):                                                   # step 2
            for v in V[c]:
                P = 1.0
                for j in V[c]:
                    if j != v:
                        P *= np.tanh(q[(j, c)] / 2)
                P = min(max(P, -TANH_PRODUCT_LIMIT), TANH_PRODUCT_LIMIT)
                r[(c, v)] = float(np.log((1 + P) / (1 - P)))
        for v in range(n):                                                   # step 3
            for c in C[v]:
                q[(v, c)] = float(channel_llr[v]) + sum(r[(j, v)] for j in C[v] if j != c)
        app = np.array([channel_llr[v] + sum(r[(j, v)] for j in C[v]) for v in range(n)])   # step 4
        x_hat = (app <= 0).astype(np.uint8)                                  # step 5
        history.append({"r": r, "q": dict(q), "app": app, "x_hat": x_hat,
                        "syndrome": H @ x_hat % 2})                          # step 6 (checked by caller)
    return history
