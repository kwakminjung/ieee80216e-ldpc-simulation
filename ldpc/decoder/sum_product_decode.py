"""Sum-product (iterative message passing) LDPC decoder, slides 13-14."""

import numpy as np

from ldpc.channel.hard_decision import hard_decision
from ldpc.decoder.build_tanner_graph import build_tanner_graph
from ldpc.decoder.check_node_update import check_node_update


def sum_product_decode(channel_llr, H, max_iterations=50):
    """Decode N received words at once.

    Slide steps, per iteration t:
      1. init        q_{v->c} = q_v                         (channel LLR on every edge)
      2. check node  r_{c->v} = log((1 + P) / (1 - P))      check_node_update()
      4. APP         l_v = q_v + sum_{j in C(v)} r_{j->v}
      3. variable    q_{v->c} = q_v + sum_{j in C(v)\\{c}} r_{j->v} = l_v - r_{c->v}
      5. decision    x_v = 0 if l_v > 0 else 1              hard_decision()
      6. stop        if H x^T = 0 (all checks pass), else next iteration
    Step 4 is computed before step 3 because step 3 is "l_v without the message
    that came from c itself" -- same numbers, fewer additions.

    A word that passes all checks stops; the others keep iterating, up to
    max_iterations.

    Parameters
    ----------
    channel_llr : (n,) or (N, n) float array, q_v = 2 y_v / sigma^2
    H : (m, n) 0/1 parity-check matrix
    max_iterations : int, I_max (50 in the project)

    Returns
    -------
    x_hat : (n,) or (N, n) uint8, decoded codeword(s); message = x_hat[..., :k]
    iterations : int or (N,) int, iterations used (= max_iterations if never all checks passed)
    """
    graph = build_tanner_graph(H)
    llr = np.atleast_2d(np.asarray(channel_llr, dtype=float))
    N, n = llr.shape

    x_hat = hard_decision(llr)
    iterations = np.full(N, max_iterations)
    active = np.arange(N)                               # words still being decoded
    llr_a = llr
    q_vc = llr_a[:, graph.edge_var]                     # step 1

    for t in range(1, max_iterations + 1):
        r_cv = check_node_update(q_vc, graph)                               # step 2
        r_ext = np.concatenate([r_cv, np.zeros((len(active), 1))], axis=1)  # dummy edge adds 0
        app = llr_a + r_ext[:, graph.var_edges].sum(axis=2)                 # step 4
        q_vc = app[:, graph.edge_var] - r_cv                                # step 3
        x_a = hard_decision(app)                                            # step 5
        x_hat[active] = x_a

        x_ext = np.concatenate([x_a, np.zeros((len(active), 1), dtype=np.uint8)], axis=1)
        passed = ~(x_ext[:, graph.check_vars].sum(axis=2) % 2).any(axis=1)  # step 6: H x^T = 0 ?
        iterations[active[passed]] = t
        keep = ~passed
        active, llr_a, q_vc = active[keep], llr_a[keep], q_vc[keep]
        if active.size == 0:
            break

    if np.ndim(channel_llr) == 1:
        return x_hat[0], int(iterations[0])
    return x_hat, iterations
