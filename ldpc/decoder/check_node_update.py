"""Check-node update of the sum-product decoder (project description slide 13, step 2)."""

import numpy as np

# tanh-products are clipped to +-LIMIT so the log stays finite; |r| <= log(2 / 1e-12) ~ 28.3
TANH_PRODUCT_LIMIT = 1.0 - 1e-12


def check_node_update(q_vc, graph):
    """r_{c->v} = log( (1 + P) / (1 - P) ),  P = product over j in V(c)\\{v} of tanh(q_{j->c} / 2).

    Meaning: check c tells bit v what the OTHER bits of the check imply about it.
      * sign of r : parity of the others' signs -> the value v needs for an even check
      * size of r : limited by the least reliable other bit (tanh of a small q is small)

    "All others except v" is computed without division: for the bits of one check
    in order t_0 .. t_{d-1}, the product of all except t_i is
        (t_0 ... t_{i-1}) * (t_{i+1} ... t_{d-1})   = left part * right part.

    Parameters
    ----------
    q_vc : (N, E) float array, variable-to-check messages on every edge (N codewords)
    graph : TannerGraph from build_tanner_graph()

    Returns
    -------
    r_cv : (N, E) float array, check-to-variable messages on every edge
    """
    N, E = q_vc.shape
    t = np.tanh(q_vc / 2.0)
    t = np.concatenate([t, np.ones((N, 1))], axis=1)   # dummy edge E: tanh = 1, no effect on a product
    T = t[:, graph.check_edges]                        # (N, m, d): the tanh values of each check

    left = np.ones_like(T)                             # left[..., i]  = t_0 * ... * t_{i-1}
    left[..., 1:] = np.cumprod(T[..., :-1], axis=-1)
    right = np.ones_like(T)                            # right[..., i] = t_{i+1} * ... * t_{d-1}
    right[..., :-1] = np.cumprod(T[..., ::-1], axis=-1)[..., :-1][..., ::-1]
    P = np.clip(left * right, -TANH_PRODUCT_LIMIT, TANH_PRODUCT_LIMIT)

    r = np.log((1.0 + P) / (1.0 - P))                  # (N, m, d)
    real = graph.check_edges < E                       # drop the dummy slots
    r_cv = np.empty((N, E))
    r_cv[:, graph.check_edges[real]] = r[:, real]
    return r_cv
